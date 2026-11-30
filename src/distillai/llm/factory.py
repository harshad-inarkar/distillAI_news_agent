import json
import os
import re
import time
from typing import Any, TypeVar, get_args, get_origin

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from distillai.config import AppConfig

T = TypeVar("T", bound=BaseModel)


class LLMFactory:
    """Routes fast/smart inference calls across Kaggle vLLM, Gemini, and OpenRouter."""

    def __init__(self, config: AppConfig):
        self.config = config

    def get_llm(
        self,
        tier: str = "fast",
        provider: str | None = None,
        temperature: float = 0.1,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
    ) -> ChatOpenAI | ChatGoogleGenerativeAI:
        llm_cfg = self.config.llm
        prov = str(
            provider or os.getenv("LLM_PROVIDER") or llm_cfg["default_provider"]
        ).lower()
        is_fast = tier == "fast"
        tok_cap = max_tokens or (
            llm_cfg["fast_max_tokens"] if is_fast else llm_cfg["smart_max_tokens"]
        )
        use_thinking = (not is_fast) if enable_thinking is None else enable_thinking

        if prov == "gemini":
            model = os.getenv(
                "GEMINI_FAST_MODEL" if is_fast else "GEMINI_SMART_MODEL",
                llm_cfg["gemini_fast_model"]
                if is_fast
                else llm_cfg["gemini_smart_model"],
            )
            kwargs = (
                {"thinking_budget": 0}
                if (not use_thinking and "gemini" in model.lower())
                else {}
            )
            return ChatGoogleGenerativeAI(
                model=model,
                google_api_key=os.getenv("GEMINI_API_KEY"),
                temperature=temperature,
                max_output_tokens=tok_cap,
                timeout=30 if is_fast else 90,
                max_retries=2,
                **kwargs,
            )

        if prov == "openrouter":
            model = os.getenv(
                "OPENROUTER_FAST_MODEL" if is_fast else "OPENROUTER_SMART_MODEL",
                llm_cfg["openrouter_fast_model"]
                if is_fast
                else llm_cfg["openrouter_smart_model"],
            )
            extra_body = {"reasoning": {"enabled": False}} if not use_thinking else None
            return ChatOpenAI(  # type: ignore[call-arg]
                model=model,
                api_key=os.getenv("OPENROUTER_API_KEY"),
                base_url="https://openrouter.ai/api/v1",
                temperature=temperature,
                max_tokens=tok_cap,
                timeout=30,
                max_retries=1,
                default_headers={
                    "HTTP-Referer": "http://localhost:8501",
                    "X-Title": "DistillAI",
                },
                extra_body=extra_body,
            )

        if prov == "kaggle_vllm":
            base_url = os.getenv(
                "KAGGLE_FAST_URL" if is_fast else "KAGGLE_SMART_URL",
                os.getenv("KAGGLE_BASE_URL"),
            )
            model = os.getenv(
                "KAGGLE_FAST_MODEL" if is_fast else "KAGGLE_SMART_MODEL",
                os.getenv("KAGGLE_MODEL_NAME", llm_cfg["kaggle_default_model"]),
            )
            extra_body = (
                {"chat_template_kwargs": {"enable_thinking": use_thinking}}
                if (model and "Qwen3" in model)
                else None
            )
            return ChatOpenAI(  # type: ignore[call-arg]
                model=model,
                api_key=os.getenv("KAGGLE_API_KEY", "kaggle-demo-key"),
                base_url=base_url,
                temperature=temperature,
                max_tokens=tok_cap,
                timeout=35 if is_fast else 90,
                max_retries=1,
                extra_body=extra_body,
            )

        raise ValueError(f"Unsupported LLM_PROVIDER: {prov}")

    @staticmethod
    def strip_thinking(text: str) -> str:
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        return re.sub(r"^<think>\s*", "", cleaned).strip()

    @staticmethod
    def _parse_retry_delay(err: str, attempt: int) -> float | None:
        low = err.lower()
        if "limit: 0" in low or "perday" in low or "per_day" in low:
            return None
        match = re.search(r"retry\s*(?:in|after)?\s*([\d.]+)\s*s", err, re.IGNORECASE)
        if match:
            return min(65.0, float(match.group(1)) + 2.0)
        return 15.0 * (attempt + 1)

    @classmethod
    def _schema_example(cls, schema: type[BaseModel]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, field in schema.model_fields.items():
            ann = field.annotation
            args = get_args(ann)
            if (
                get_origin(ann) is list
                and args
                and isinstance(args[0], type)
                and issubclass(args[0], BaseModel)
            ):
                out[name] = [cls._schema_example(args[0])]
            else:
                out[name] = field.description or str(ann)
        return out

    def invoke_structured(self, llm: Any, schema: type[T], prompt: str) -> T:
        example_spec = self._schema_example(schema)
        last_err: Exception | None = None

        for attempt in range(3):
            try:
                return llm.with_structured_output(schema).invoke(prompt)
            except Exception as e:
                last_err = e
                err = str(e)
                if any(
                    k in err
                    for k in ("Error code: 429", "HTTP 429", "RESOURCE_EXHAUSTED")
                ):
                    delay = self._parse_retry_delay(err, attempt)
                    if delay is None or attempt == 2:
                        print(f"[API ERROR 429] {err[:240]}", flush=True)
                        raise
                    print(
                        f"[Rate Limit 429] Waiting {delay:.0f}s before retry "
                        f"({attempt + 1}/3)...",
                        flush=True,
                    )
                    time.sleep(delay)
                    continue
                if any(
                    k in err for k in ("504", "DEADLINE_EXCEEDED", "503", "UNAVAILABLE")
                ):
                    time.sleep(3 * (attempt + 1))
                    continue
                if any(
                    k in err
                    for k in ("Error code: 401", "Error code: 403", "Error code: 404")
                ):
                    print(f"[API ERROR] {err[:200]}", flush=True)
                    raise

                json_prompt = (
                    f"{prompt}\n\n"
                    "Return ONLY a valid JSON object matching this exact structure:\n"
                    f"{json.dumps(example_spec, indent=2)}\n"
                    "Do NOT wrap inside 'properties' or 'schema'. "
                    "No markdown fences, no extra text."
                )
                try:
                    raw = self.strip_thinking(llm.invoke(json_prompt).content)
                    match = re.search(r"\{.*\}", raw, re.DOTALL)
                    if not match:
                        continue
                    data = json.loads(match.group(0))
                    if (
                        isinstance(data, dict)
                        and isinstance(data.get("properties"), dict)
                        and not (set(schema.model_fields) & set(data))
                    ):
                        data = data["properties"]
                    return schema.model_validate(data)
                except Exception as parse_err:
                    last_err = parse_err
                    continue

        raise TimeoutError(f"Structured output failed after 3 attempts: {last_err}")

    def get_dynamic_providers(self) -> list[tuple[str, str]]:
        opts = []
        if os.getenv("KAGGLE_FAST_URL") or os.getenv("KAGGLE_BASE_URL"):
            m = os.getenv("KAGGLE_FAST_MODEL", os.getenv("KAGGLE_MODEL_NAME", "vLLM"))
            opts.append(("kaggle_vllm", f"kaggle_vllm ({m.split('/')[-1]}) ✅"))
        else:
            opts.append(("kaggle_vllm", "kaggle_vllm (set KAGGLE_FAST_URL)"))

        if os.getenv("GEMINI_API_KEY"):
            opts.append(
                (
                    "gemini",
                    f"gemini ({os.getenv('GEMINI_FAST_MODEL', 'flash-lite')}) ✅",
                )
            )
        else:
            opts.append(("gemini", "gemini (set GEMINI_API_KEY)"))

        if os.getenv("OPENROUTER_API_KEY"):
            opts.append(("openrouter", "openrouter (free tier) ✅"))
        else:
            opts.append(("openrouter", "openrouter (set OPENROUTER_API_KEY)"))
        return opts
