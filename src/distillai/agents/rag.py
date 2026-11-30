from distillai.llm.factory import LLMFactory
from distillai.models import GroundedGate, GroundednessCheck
from distillai.storage.repository import DistillRepository


class GroundedRAGAgent:
    """Multi-turn conversational RAG with 3-layer anti-hallucination guardrails."""

    def __init__(self, repo: DistillRepository, llm_factory: LLMFactory):
        self.repo = repo
        self.llm = llm_factory
        self.config = repo.config

    def _contextualize_query(
        self, question: str, history: list[dict[str, str]], provider: str | None
    ) -> str:
        if not history:
            return question
        recent = "\n".join(
            f"{m['role'].upper()}: {m['content'][:250]}" for m in history[-4:]
        )
        fast_llm = self.llm.get_llm(
            tier="fast",
            provider=provider,
            temperature=0.0,
            max_tokens=80,
            enable_thinking=False,
        )
        prompt = (
            "Rewrite the user's latest question into a standalone search query "
            "ONLY if it uses pronouns or references ('it', 'that model', "
            "'this paper') referring to the history.\n"
            "If the latest question is about a new or unrelated topic "
            "(like general coding or algorithms), return the latest question "
            "UNCHANGED.\n"
            "Return ONLY the query text.\n\n"
            "History:\n"
            f"{recent}\n\n"
            f"Latest question: {question}"
        )
        return self.llm.strip_thinking(fast_llm.invoke(prompt).content) or question

    def answer(
        self,
        question: str,
        chat_history: list[dict[str, str]] | None = None,
        provider: str | None = None,
    ) -> str:
        # Check SQLite (not Chroma) so empty Chroma triggers automatic self-heal rebuild
        if self.repo.sqlite.count_items() == 0:
            return "Your feed is empty. Click **Run Agent Sync** first."

        history = chat_history or []
        search_query = self._contextualize_query(question, history, provider)

        # Layer 1: Distance-gated retrieval
        docs = self.repo.vector.query_items(
            search_query,
            n_results=int(self.config.agent["rag_n_results"]),
            max_distance=float(self.config.agent["rag_max_distance"]),
        )
        if not docs:
            return (
                "🛡️ **Out of Scope:** I can only answer questions grounded in "
                "your curated DistillAI feed. "
                "No matching updates were found for this query."
            )

        context = "\n\n---\n\n".join(docs)
        gate_llm = self.llm.get_llm(
            tier="fast",
            provider=provider,
            temperature=0.0,
            max_tokens=200,
            enable_thinking=False,
        )

        # Layer 2: Pre-generation strict answerability gate
        gate_prompt = (
            "You are a strict RAG guardrail. Decide whether the user's question "
            "can be answered EXCLUSIVELY using facts explicitly written in the "
            "Retrieved Documents below.\n"
            "Set answerable=False if:\n"
            "- The user asks to write code, scripts, tutorials, or algorithms "
            "not explicitly shown in the documents.\n"
            "- The user asks for general knowledge, math, or external facts "
            "missing from the documents.\n\n"
            "Retrieved Documents:\n"
            f"{context}\n\n"
            f"User Question: {search_query}"
        )
        gate = self.llm.invoke_structured(gate_llm, GroundedGate, gate_prompt)
        if not gate.answerable:
            return (
                f"🛡️ **Not in Retrieved Feed:** {gate.reason}\n\n"
                "I am restricted to answering strictly from facts explicitly "
                "present in your curated DistillAI updates."
            )

        # Layer 3a: Zero-temperature strictly grounded generation
        smart_llm = self.llm.get_llm(
            tier="smart",
            provider=provider,
            temperature=0.0,
            max_tokens=500,
            enable_thinking=False,
        )
        system_prompt = (
            "You are DistillAI, a strictly grounded AI news analyst.\n"
            "MANDATORY RULES:\n"
            "1. Answer ONLY using facts explicitly stated in the Curated "
            "Updates below.\n"
            "2. NEVER use outside knowledge, NEVER extrapolate, and NEVER write "
            "code or scripts unless that exact code appears verbatim in the "
            "Curated Updates.\n"
            "3. If any part of the question is not explicitly supported, state "
            "clearly that it is not mentioned in your feed.\n"
            "4. Cite the exact item title(s) for every claim.\n"
            "5. Never output internal reasoning or <think> tags.\n\n"
            "Curated Updates:\n"
            f"{context}"
        )
        messages: list[tuple[str, str]] = [("system", system_prompt)]
        messages.extend(
            ("human" if msg["role"] == "user" else "assistant", msg["content"])
            for msg in history[-4:]
        )
        messages.append(("human", question))

        draft = self.llm.strip_thinking(smart_llm.invoke(messages).content)

        # Layer 3b: Post-generation faithfulness verifier
        verify_prompt = (
            "Verify whether EVERY claim, metric, entity, and code snippet in "
            "the Draft Answer is explicitly supported by the Retrieved "
            "Documents.\n"
            "If the draft adds any external knowledge, invented code, or "
            "unsupported detail, set is_grounded=False.\n\n"
            "Retrieved Documents:\n"
            f"{context}\n\n"
            "Draft Answer:\n"
            f"{draft}"
        )
        check = self.llm.invoke_structured(gate_llm, GroundednessCheck, verify_prompt)
        if not check.is_grounded:
            return (
                "🛡️ **Blocked Ungrounded Response:** The draft included details "
                f"not present in your feed ({check.unsupported_claim}).\n\n"
                "Try asking specifically about the summaries, tags, or "
                "takeaways recorded in your curated updates."
            )
        return draft
