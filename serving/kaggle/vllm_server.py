import json
import re
import signal
import stat
import subprocess
import time
import urllib.request
from collections import deque
from datetime import timedelta
from pathlib import Path

from IPython.display import HTML, display, update_display

"""
import tomllib
from pathlib import Path

_SERVING_CFG = {}
for _p in (Path("config/app.toml"), Path("../../config/app.toml")):
    if _p.exists():
        with open(_p, "rb") as _f:
            _SERVING_CFG = tomllib.load(_f).get("serving", {})
        break

MODEL = _SERVING_CFG.get("model", "Qwen/Qwen3-8B-AWQ")
API_KEY = _SERVING_CFG.get("api_key", "kaggle-demo-key")
PORT = int(_SERVING_CFG.get("port", 8000))
MAX_MODEL_LEN = int(_SERVING_CFG.get("max_model_len", 4096))
GPU_MEM_UTIL = float(_SERVING_CFG.get("gpu_mem_util", 0.88))
ENABLE_NGRAM_SPEC = bool(_SERVING_CFG.get("enable_ngram_spec", True))
REFRESH_SEC = int(_SERVING_CFG.get("refresh_sec", 2))
ROLLING_WINDOW_SEC = int(_SERVING_CFG.get("rolling_window_sec", 15))
VLLM_LOG = "vllm_server.log"
TUNNEL_LOG = "cloudflared.log"


"""


# ===================== CONFIGURATION =====================
MODEL = "Qwen/Qwen3-8B-AWQ"
# MODEL = "Qwen/Qwen3-14B-AWQ"
# MODEL = "Qwen/Qwen3-32B-AWQ"

API_KEY = "kaggle-demo-key"
PORT = 8000
MAX_MODEL_LEN = 4096
GPU_MEM_UTIL = 0.88
ENABLE_NGRAM_SPEC = True
REFRESH_SEC = 2
ROLLING_WINDOW_SEC = 15
VLLM_LOG = "vllm_server.log"
TUNNEL_LOG = "cloudflared.log"
# =========================================================

IS_LARGE_MODEL = any(tag in MODEL for tag in ("30B", "32B", "27B", "70B"))
TP_SIZE = 2 if IS_LARGE_MODEL else 1
DP_SIZE = 1 if IS_LARGE_MODEL else 2
PARALLEL_LABEL = f"TP={TP_SIZE}" if IS_LARGE_MODEL else f"DP={DP_SIZE}"
DASH_ID = "vllm_prod_dashboard"


def render_loading(pct: int, stage: str, elapsed: float, detail: str = ""):
    detail_html = (
        f"<div style='margin-top:6px;font-size:11px;color:#6e7681;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;'>{detail}</div>"
        if detail
        else ""
    )
    html = f"""
    <div style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;background:#0d1117;color:#e6edf3;
                border:1px solid #30363d;border-radius:12px;padding:18px;max-width:820px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
        <span style="font-weight:700;color:#2dd4bf;">⚡ vLLM Production Server ({PARALLEL_LABEL}, CUDA Graphs) — Starting</span>
        <span style="color:#8b949e;font-size:12px;">Elapsed: {int(elapsed)}s</span>
      </div>
      <div style="background:#161b22;border-radius:8px;height:14px;overflow:hidden;border:1px solid #30363d;">
        <div style="width:{pct}%;height:100%;background:linear-gradient(90deg,#14b8a6,#22c55e);transition:width 0.4s;"></div>
      </div>
      <div style="margin-top:8px;font-size:13px;color:#9ca3af;">[{pct:3d}%] {stage}</div>
      {detail_html}
    </div>
    """
    update_display(HTML(html), display_id=DASH_ID)


def silent_setup(t0: float):
    render_loading(8, "Checking vLLM & cloudflared binaries...", time.time() - t0)
    if (
        subprocess.run(
            ["python3", "-c", "import vllm"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        != 0
    ):
        render_loading(15, "Installing vLLM (silent)...", time.time() - t0)
        with open("install.log", "w") as lf:
            subprocess.run(
                ["pip", "install", "-q", "vllm"], stdout=lf, stderr=lf, check=True
            )
    if not Path("./cloudflared").exists():
        render_loading(22, "Downloading cloudflared...", time.time() - t0)
        subprocess.run(
            [
                "wget",
                "-q",
                "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
                "-O",
                "cloudflared",
            ],
            check=True,
        )
        Path("cloudflared").chmod(
            stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH
        )


def detect_reasoning_flags(model_name: str) -> list[str]:
    m = model_name.lower()
    if "qwen3" in m:
        return [
            "--reasoning-parser",
            "qwen3",
            "--default-chat-template-kwargs",
            '{"enable_thinking": false}',
        ]
    if "gemma-4" in m or "gemma4" in m:
        return ["--reasoning-parser", "gemma4"]
    if "deepseek-r1" in m:
        return ["--reasoning-parser", "deepseek_r1"]
    return []


def start_vllm():
    log_f = open(VLLM_LOG, "w")
    cmd = [
        "python3",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        MODEL,
        "--dtype",
        "half",
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        str(GPU_MEM_UTIL),
        "--enable-prefix-caching",
        "--api-key",
        API_KEY,
        "--port",
        str(PORT),
        "--tensor-parallel-size",
        str(TP_SIZE),
        "--data-parallel-size",
        str(DP_SIZE),
    ]

    cmd.extend(detect_reasoning_flags(model_name=MODEL))

    if ENABLE_NGRAM_SPEC:
        spec_cfg = json.dumps(
            {
                "method": "ngram",
                "num_speculative_tokens": 4,
                "prompt_lookup_min": 2,
                "prompt_lookup_max": 5,
            }
        )
        cmd.extend(["--speculative-config", spec_cfg])

    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    return proc, log_f


def start_tunnel():
    log_f = open(TUNNEL_LOG, "w")
    proc = subprocess.Popen(
        [
            "./cloudflared",
            "tunnel",
            "--url",
            f"http://localhost:{PORT}",
            "--no-autoupdate",
        ],
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    url = None
    deadline = time.time() + 30
    while time.time() < deadline:
        if Path(TUNNEL_LOG).exists():
            text = open(TUNNEL_LOG, errors="ignore").read()
            m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", text)
            if m:
                url = m.group(0)
                break
        time.sleep(0.5)
    return proc, log_f, url


def check_health() -> bool:
    try:
        with urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def infer_startup_stage(last_pct: int) -> tuple[int, str, str]:
    if not Path(VLLM_LOG).exists():
        return max(last_pct, 28), f"Booting vLLM workers ({PARALLEL_LABEL})...", ""
    lines = [ln.strip() for ln in open(VLLM_LOG, errors="ignore") if ln.strip()]
    txt = "\n".join(lines[-80:])
    last_line = lines[-1][:110] if lines else ""

    pct, stage = 32, f"Initializing vLLM engine ({PARALLEL_LABEL})..."
    if "Application startup complete" in txt or "Uvicorn running" in txt:
        pct, stage = 94, "Server started — verifying /health..."
    elif (
        "Capturing CUDA graph" in txt
        or "Graph capturing" in txt
        or "torch.compile" in txt
    ):
        pct, stage = 84, "Capturing CUDA graphs for fast decode..."
    elif "KV cache" in txt or "Available KV cache" in txt or "GPU KV cache size" in txt:
        pct, stage = 72, "Allocating KV cache blocks across 2x T4..."
    elif (
        "Loading safetensors" in txt
        or "Loading model weights" in txt
        or "Model loading took" in txt
    ):
        pct, stage = 56, "Loading quantized model weights onto GPUs..."
    elif "Fetching" in txt or "Downloading" in txt:
        pct, stage = 40, f"Downloading {MODEL} shards..."

    return max(last_pct, pct), stage, last_line


def get_gpu_stats():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        )
        gpus = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            gpus.append(
                {
                    "idx": parts[0],
                    "name": parts[1].replace("Tesla ", ""),
                    "util": float(parts[2]),
                    "mem_used": float(parts[3]) / 1024,
                    "mem_tot": float(parts[4]) / 1024,
                    "temp": parts[5],
                    "power": parts[6],
                }
            )
    except Exception:
        return []
    else:
        return gpus


def scrape_vllm_metrics() -> tuple[dict, str]:
    """Scrapes vLLM /metrics with auth header fallback and explicit error reporting."""
    metrics = {}
    try:
        req = urllib.request.Request(
            f"http://localhost:{PORT}/metrics",
            headers={"Authorization": f"Bearer {API_KEY}"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            body = r.read().decode("utf-8", errors="ignore")
    except Exception as e:
        return {}, str(e)[:60]

    for line in body.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(
            r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([+-]?(?:\d*\.?\d+(?:[eE][+-]?\d+)?|NaN|Inf))$",
            line,
        )
        if not m:
            continue
        name, labels, raw_val = m.group(1), m.group(2) or "", m.group(3)
        if raw_val in ("NaN", "Inf", "+Inf", "-Inf"):
            continue
        val = float(raw_val)

        if name == "vllm:request_success_total":
            metrics["finish_total"] = metrics.get("finish_total", 0.0) + val
            if 'finished_reason="length"' in labels:
                metrics["finish_length"] = metrics.get("finish_length", 0.0) + val
            elif 'finished_reason="abort"' in labels:
                metrics["finish_abort"] = metrics.get("finish_abort", 0.0) + val
            continue

        # Average utilization ratios across DP replicas; sum counters/queues/histograms
        if name.endswith("_perc"):
            metrics.setdefault(name, []).append(val)
        else:
            metrics[name] = metrics.get(name, 0.0) + val

    for k, v in list(metrics.items()):
        if isinstance(v, list):
            metrics[k] = sum(v) / len(v)
    return metrics, "OK"


def _avg(m: dict, base: str, fallback: str | None = None) -> float:
    c = m.get(f"{base}_count", 0.0)
    s = m.get(f"{base}_sum", 0.0)
    if c > 0:
        return s / c
    if fallback:
        c2 = m.get(f"{fallback}_count", 0.0)
        s2 = m.get(f"{fallback}_sum", 0.0)
        if c2 > 0:
            return s2 / c2
    return 0.0


def render_dashboard(
    url: str,
    uptime_s: int,
    gpus: list,
    m: dict,
    stats: dict,
    *,
    scrape_status: str,
    tunnel_restarts: int,
):
    kv_pct = (
        m.get("vllm:kv_cache_usage_perc", m.get("vllm:gpu_cache_usage_perc", 0.0))
    ) * 100
    kv_color = "#22c55e" if kv_pct < 60 else ("#f59e0b" if kv_pct < 85 else "#ef4444")

    running = int(m.get("vllm:num_requests_running", 0))
    waiting = int(m.get("vllm:num_requests_waiting", 0))
    preempts = int(m.get("vllm:num_preemptions_total", 0))

    p_hits = m.get(
        "vllm:prefix_cache_hits_total", m.get("vllm:prompt_tokens_cached_total", 0.0)
    )
    p_queries = m.get(
        "vllm:prefix_cache_queries_total", m.get("vllm:prompt_tokens_total", 0.0)
    )
    cache_hit_pct = (p_hits / p_queries * 100) if p_queries > 0 else 0.0

    ttft_ms = _avg(m, "vllm:time_to_first_token_seconds") * 1000
    tpot_ms = (
        _avg(
            m,
            "vllm:request_time_per_output_token_seconds",
            "vllm:inter_token_latency_seconds",
        )
        * 1000
    )
    e2e_s = _avg(m, "vllm:e2e_request_latency_seconds")
    queue_ms = _avg(m, "vllm:request_queue_time_seconds") * 1000
    prefill_ms = _avg(m, "vllm:request_prefill_time_seconds") * 1000
    decode_ms = _avg(m, "vllm:request_decode_time_seconds") * 1000

    # Speculative decoding acceptance rate
    draft_toks = m.get("vllm:spec_decode_num_draft_tokens_total", 0.0)
    acc_toks = m.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
    spec_acc_pct = (acc_toks / draft_toks * 100) if draft_toks > 0 else 0.0

    done = int(m.get("finish_total", 0))
    cutoffs = int(m.get("finish_length", 0))
    tot_in = int(m.get("vllm:prompt_tokens_total", 0))
    tot_out = int(m.get("vllm:generation_tokens_total", 0))

    gpu_rows = ""
    for g in gpus:
        vram_pct = (g["mem_used"] / g["mem_tot"] * 100) if g["mem_tot"] else 0
        peak_u = stats["peak_gpu_util"].get(g["idx"], g["util"])
        gpu_rows += f"""
        <tr>
          <td style="padding:6px 8px;">GPU {g["idx"]} ({g["name"]})</td>
          <td style="padding:6px 8px;color:#2dd4bf;">{g["util"]:.0f}% <span style="color:#8b949e;font-size:11px;">(pk {peak_u:.0f}%)</span></td>
          <td style="padding:6px 8px;">{g["mem_used"]:.1f} / {g["mem_tot"]:.1f} GB ({vram_pct:.0f}%)</td>
          <td style="padding:6px 8px;">{g["temp"]}°C</td>
          <td style="padding:6px 8px;">{g["power"]} W</td>
        </tr>"""

    badge_color = "#4ade80" if scrape_status == "OK" else "#f87171"
    html = f"""
    <div style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;background:#0d1117;color:#e6edf3;
                border:1px solid #30363d;border-radius:12px;padding:18px;max-width:900px;font-size:13px;">
      <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #21262d;padding-bottom:12px;margin-bottom:14px;">
        <div>
          <span style="background:#14532d;color:{badge_color};padding:3px 9px;border-radius:999px;font-weight:700;font-size:12px;">● LIVE ({scrape_status})</span>
          <span style="margin-left:10px;font-weight:700;font-size:14px;">{MODEL}</span>
          <span style="margin-left:8px;color:#8b949e;font-size:11px;">[{PARALLEL_LABEL} · CUDA Graphs · {"N-Gram" if ENABLE_NGRAM_SPEC else "Std"}]</span>
        </div>
        <span style="color:#8b949e;font-size:12px;">Uptime: {timedelta(seconds=uptime_s)!s} · Tunnel Restarts: {tunnel_restarts}</span>
      </div>

      <div style="background:#161b22;border:1px solid #2dd4bf55;border-radius:8px;padding:12px;margin-bottom:14px;">
        <div style="color:#8b949e;font-size:11px;margin-bottom:4px;">OPENAI-COMPATIBLE BASE URL (copy to .env)</div>
        <div style="color:#2dd4bf;font-size:15px;font-weight:700;word-break:break-all;">{url}/v1</div>
      </div>

      <div style="margin-bottom:14px;">
        <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
          <span style="color:#8b949e;">KV Cache Occupancy (Peak: {stats["peak_kv"]:.1f}%)</span>
          <span style="color:{kv_color};font-weight:700;">{kv_pct:.1f}%</span>
        </div>
        <div style="background:#161b22;border-radius:6px;height:10px;overflow:hidden;border:1px solid #30363d;">
          <div style="width:{min(100, kv_pct):.1f}%;height:100%;background:{kv_color};"></div>
        </div>
      </div>

      <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:10px;">
        <div style="background:#161b22;border:1px solid #21262d;border-radius:8px;padding:10px;">
          <div style="color:#8b949e;font-size:11px;">QUEUE (RUN / WAIT)</div>
          <div style="font-size:16px;font-weight:700;margin-top:3px;">{running} / {waiting}</div>
          <div style="color:#8b949e;font-size:11px;">Peak Run: {stats["peak_run"]} · Preempt: {preempts}</div>
        </div>
        <div style="background:#161b22;border:1px solid #21262d;border-radius:8px;padding:10px;">
          <div style="color:#8b949e;font-size:11px;">GEN THROUGHPUT ({ROLLING_WINDOW_SEC}s)</div>
          <div style="font-size:16px;font-weight:700;color:#2dd4bf;margin-top:3px;">{stats["roll_gen_tps"]:.1f} tok/s</div>
          <div style="color:#8b949e;font-size:11px;">Peak: {stats["peak_gen_tps"]:.1f} · Prefill: {stats["roll_prompt_tps"]:.0f}</div>
        </div>
        <div style="background:#161b22;border:1px solid #21262d;border-radius:8px;padding:10px;">
          <div style="color:#8b949e;font-size:11px;">LATENCY (TTFT / TPOT)</div>
          <div style="font-size:16px;font-weight:700;margin-top:3px;">{ttft_ms:.0f} ms / {tpot_ms:.1f} ms</div>
          <div style="color:#8b949e;font-size:11px;">E2E: {e2e_s:.2f}s · Queue: {queue_ms:.0f} ms</div>
        </div>
        <div style="background:#161b22;border:1px solid #21262d;border-radius:8px;padding:10px;">
          <div style="color:#8b949e;font-size:11px;">CACHE / SPEC / DONE</div>
          <div style="font-size:16px;font-weight:700;margin-top:3px;">{cache_hit_pct:.1f}% <span style="font-size:11px;color:#8b949e;">prefix</span></div>
          <div style="color:#8b949e;font-size:11px;">Spec: {spec_acc_pct:.0f}% · Done: {done} (Cut: {cutoffs})</div>
        </div>
      </div>

      <div style="display:flex;justify-content:space-between;background:#161b22;border:1px solid #21262d;border-radius:8px;padding:8px 12px;margin-bottom:14px;font-size:12px;color:#8b949e;">
        <span>Total Tokens: <b style="color:#e6edf3;">{tot_in:,}</b> in / <b style="color:#2dd4bf;">{tot_out:,}</b> out</span>
        <span>Phase Avg: Prefill <b style="color:#e6edf3;">{prefill_ms:.0f} ms</b> · Decode <b style="color:#e6edf3;">{decode_ms:.0f} ms</b></span>
      </div>

      <table style="width:100%;border-collapse:collapse;background:#161b22;border:1px solid #21262d;border-radius:8px;overflow:hidden;">
        <thead>
          <tr style="color:#8b949e;text-align:left;border-bottom:1px solid #21262d;font-size:11px;">
            <th style="padding:6px 8px;">DEVICE</th><th style="padding:6px 8px;">GPU UTIL (PEAK)</th>
            <th style="padding:6px 8px;">VRAM</th><th style="padding:6px 8px;">TEMP</th><th style="padding:6px 8px;">POWER</th>
          </tr>
        </thead>
        <tbody>{gpu_rows}</tbody>
      </table>
    </div>
    """
    update_display(HTML(html), display_id=DASH_ID)


def main():
    t0 = time.time()
    display(HTML("<div>Initializing...</div>"), display_id=DASH_ID)
    silent_setup(t0)

    vllm_proc, vllm_log_f = start_vllm()
    tunnel_proc, tunnel_log_f, public_url = None, None, None
    tunnel_restarts = 0

    def cleanup(*_):
        for p in (tunnel_proc, vllm_proc):
            if p and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
        for f in (tunnel_log_f, vllm_log_f):
            if f:
                f.close()

    signal.signal(signal.SIGTERM, cleanup)

    try:
        last_pct = 25
        while not check_health():
            if vllm_proc.poll() is not None:
                tail = "".join(open(VLLM_LOG, errors="ignore").readlines()[-25:])
                update_display(
                    HTML(
                        f"<pre style='color:#f87171;background:#0d1117;padding:12px;'>❌ vLLM crashed on startup:\n{tail}</pre>"
                    ),
                    display_id=DASH_ID,
                )
                return
            last_pct, stage, detail = infer_startup_stage(last_pct)
            render_loading(last_pct, stage, time.time() - t0, detail)
            time.sleep(2)

        render_loading(
            96, "vLLM healthy — opening Cloudflare tunnel...", time.time() - t0
        )
        tunnel_proc, tunnel_log_f, public_url = start_tunnel()
        if not public_url:
            update_display(
                HTML(
                    "<pre style='color:#f87171;'>❌ Failed to acquire Cloudflare URL. Check cloudflared.log.</pre>"
                ),
                display_id=DASH_ID,
            )
            cleanup()
            return

        up_since = time.time()
        history = deque()  # (timestamp, prompt_tokens, gen_tokens)
        last_good_metrics = {}
        stats = {
            "roll_prompt_tps": 0.0,
            "roll_gen_tps": 0.0,
            "peak_gen_tps": 0.0,
            "peak_run": 0,
            "peak_kv": 0.0,
            "peak_gpu_util": {},
        }

        while True:
            if vllm_proc.poll() is not None:
                tail = "".join(open(VLLM_LOG, errors="ignore").readlines()[-25:])
                update_display(
                    HTML(
                        f"<pre style='color:#f87171;background:#0d1117;padding:12px;'>❌ vLLM process exited:\n{tail}</pre>"
                    ),
                    display_id=DASH_ID,
                )
                break

            if tunnel_proc.poll() is not None:
                tunnel_log_f.close()
                tunnel_proc, tunnel_log_f, new_url = start_tunnel()
                if new_url:
                    public_url = new_url
                    tunnel_restarts += 1

            now = time.time()
            m, scrape_status = scrape_vllm_metrics()
            if scrape_status == "OK" and m:
                last_good_metrics = m
                cur_p = m.get("vllm:prompt_tokens_total", 0.0)
                cur_g = m.get("vllm:generation_tokens_total", 0.0)
                history.append((now, cur_p, cur_g))
                while len(history) > 2 and (now - history[0][0]) > ROLLING_WINDOW_SEC:
                    history.popleft()

                if len(history) >= 2:
                    dt = max(0.5, history[-1][0] - history[0][0])
                    stats["roll_prompt_tps"] = max(
                        0.0, (history[-1][1] - history[0][1]) / dt
                    )
                    stats["roll_gen_tps"] = max(
                        0.0, (history[-1][2] - history[0][2]) / dt
                    )
                    # Instantaneous interval for true peak tok/s
                    dt_i = max(0.5, history[-1][0] - history[-2][0])
                    inst_g = max(0.0, (history[-1][2] - history[-2][2]) / dt_i)
                    stats["peak_gen_tps"] = max(stats["peak_gen_tps"], inst_g)

                stats["peak_run"] = max(
                    stats["peak_run"], int(m.get("vllm:num_requests_running", 0))
                )
                kv_now = (
                    m.get(
                        "vllm:kv_cache_usage_perc",
                        m.get("vllm:gpu_cache_usage_perc", 0.0),
                    )
                ) * 100
                stats["peak_kv"] = max(stats["peak_kv"], kv_now)
            else:
                m = last_good_metrics

            gpus = get_gpu_stats()
            for g in gpus:
                stats["peak_gpu_util"][g["idx"]] = max(
                    stats["peak_gpu_util"].get(g["idx"], 0.0), g["util"]
                )

            render_dashboard(
                public_url,
                int(now - up_since),
                gpus,
                m,
                stats,
                scrape_status=scrape_status,
                tunnel_restarts=tunnel_restarts,
            )
            time.sleep(REFRESH_SEC)

    except KeyboardInterrupt:
        update_display(
            HTML(
                "<div style='color:#f59e0b;font-family:monospace;'>⏹ Server stopped cleanly.</div>"
            ),
            display_id=DASH_ID,
        )
    finally:
        cleanup()


main()
