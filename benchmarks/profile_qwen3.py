"""Profile Qwen3: kernels per token, GPU busy vs idle, with every module named.

Times N decode steps without the profiler (true wall time), then profiles
N more decode steps and one prefill. Every module shows in the trace under
its real name (layers.3.self_attn.q_proj), with input shapes on each op.
Writes two Perfetto traces, a top-ops table, and one JSON summary row.

--engine graph: decode steps are DecodeGraph replays instead. No Python runs
inside a replay, so there are no module names; the trace shows the kernels and
one cudaGraphLaunch per token. Prefill is eager in both, so it is skipped.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from nanoinfer.cuda_graph import DecodeGraph
from nanoinfer.kv_cache import KVCache
from nanoinfer.models.qwen3 import Qwen3Model
from nanoinfer.tokenizer import Qwen3Tokenizer

REPO = "Qwen/Qwen3-0.6B"
MESSAGES = [{"role": "user", "content": "Explain how a CPU cache works, step by step."}]
GPU_CATS = (
    "kernel",
    "gpu_memcpy",
    "gpu_memset",
)  # trace categories that run on the GPU
ACTIVITIES = [ProfilerActivity.CPU, ProfilerActivity.CUDA]


def label_modules(model):
    """Name every module in the trace (layers.3.self_attn.q_proj) using hooks.

    Pre-hook opens a record_function label, post-hook closes it.
    Hooks cost CPU time: attach only while profiling, then remove the handles.
    """
    handles = []
    for name, module in model.named_modules():
        if not name:
            continue  # the root model: decode_step / prefill already label it

        def pre(mod, args, name=name):
            mod._prof_label = record_function(name)
            mod._prof_label.__enter__()

        def post(mod, args, out):
            mod._prof_label.__exit__(None, None, None)

        handles.append(module.register_forward_pre_hook(pre))
        handles.append(module.register_forward_hook(post))
    return handles


def decode_steps(model, cache, next_id, k):
    """k greedy decode steps: 1 token in, 1 token out (what generate() does per step)."""
    for _ in range(k):
        with record_function("decode_step"):  # one labeled block per token in the trace
            logits = model(next_id, cache=cache)[:, -1, :]
            next_id = logits.argmax(dim=-1, keepdim=True)  # (1, 1)
    return next_id


def graph_steps(graph, next_id, pos, k):
    """k greedy decode steps as graph replays; the token goes into slot pos, pos+1, ..."""
    for i in range(k):
        with record_function("decode_step"):
            logits = graph.step(next_id, pos + i)
            next_id = logits.argmax(dim=-1, keepdim=True)  # (1, 1)
    return next_id


def gpu_stats(trace_path, steps):
    """From the trace: kernels, launches and GPU busy ms, each per decode step."""
    with open(trace_path) as f:
        events = json.load(f)["traceEvents"]
    gpu = [e for e in events if e.get("cat") in GPU_CATS]
    kernels = [e for e in gpu if e["cat"] == "kernel"]
    launches = [  # one cudaGraphLaunch starts a whole graph: it counts as one
        e
        for e in events
        if e.get("cat") == "cuda_runtime"
        and ("LaunchKernel" in e.get("name", "") or "GraphLaunch" in e.get("name", ""))
    ]
    busy_us = sum(e["dur"] for e in gpu)  # one stream: kernels never overlap
    return len(kernels) / steps, len(launches) / steps, busy_us / steps / 1000


def main():
    p = argparse.ArgumentParser(description="Profile Qwen3 decode and prefill.")
    p.add_argument("-d", "--device", default="cuda")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--engine", choices=("eager", "graph"), default="eager")
    p.add_argument("--commit", default="unknown")
    p.add_argument("--out-dir", default="benchmarks/results")
    args = p.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = Qwen3Tokenizer(REPO)
    idx = torch.tensor([tok.encode(tok.apply_chat_template(MESSAGES))], device=device)
    T = idx.shape[1]
    model = Qwen3Model.from_pretrained(REPO, dtype=torch.bfloat16).to(device)

    # Room for prefill + warmup + timed + profiled steps.
    max_len = T + args.warmup + 2 * args.steps + 1
    graph = args.engine == "graph"
    suffix = "_graph" if graph else ""

    with torch.no_grad():
        # Prefill once, then warm up (first CUDA calls are slow: lazy init, allocator).
        if graph:
            dg = DecodeGraph(model, batch=1, max_len=max_len)  # capture: once
            logits = model(
                idx, cache=dg.cache, positions=torch.arange(T, device=device)
            )
            pos = T  # next free slot

            def steps(next_id, k):
                nonlocal pos
                next_id = graph_steps(dg, next_id, pos, k)
                pos += k
                return next_id
        else:
            cache = KVCache(model.cfg.n_layers, max_len)
            logits = model(idx, cache=cache)

            def steps(next_id, k):
                return decode_steps(model, cache, next_id, k)

        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        next_id = steps(next_id, args.warmup)
        torch.cuda.synchronize()

        # 1) True wall time per token: no profiler, no hooks.
        start = time.perf_counter()
        next_id = steps(next_id, args.steps)
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - start) * 1000 / args.steps

        # names on from here on (a graph replay runs no Python: nothing to hook)
        handles = [] if graph else label_modules(model)

        # 2) Profile the same number of decode steps.
        with profile(activities=ACTIVITIES, record_shapes=True) as prof:
            next_id = steps(next_id, args.steps)
            torch.cuda.synchronize()
        # Export NOW: starting another profiler wipes this one's GPU events.
        trace_path = out_dir / f"trace_qwen3_decode{suffix}.json"
        prof.export_chrome_trace(str(trace_path))

        # 3) Profile one prefill (whole prompt, fresh cache) to compare.
        if not graph:  # prefill is eager either way: the eager run covers it
            prefill_cache = KVCache(model.cfg.n_layers, T)
            with profile(activities=ACTIVITIES, record_shapes=True) as pprof:
                with record_function("prefill"):
                    model(idx, cache=prefill_cache)
                torch.cuda.synchronize()
            pprof.export_chrome_trace(str(out_dir / "trace_qwen3_prefill.json"))

        for h in handles:
            h.remove()  # names off: the model is back to normal

    kernels, launches, busy_ms = gpu_stats(trace_path, args.steps)

    ka = prof.key_averages()
    table = (
        "== by CPU time (what Python + dispatch cost) ==\n"
        + ka.table(sort_by="self_cpu_time_total", row_limit=20)
        + "\n\n== by GPU time (what the kernels cost) ==\n"
        + ka.table(sort_by="self_device_time_total", row_limit=20)
    )
    (out_dir / f"top_ops_qwen3_decode{suffix}.txt").write_text(table)
    print(table)

    row = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "commit": args.commit,
        "bench": "qwen3_profile_decode",
        "engine": "nano-infer-graph" if graph else "nano-infer",
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "dtype": "bf16",
        "batch": 1,
        "prompt_len": T,
        "steps": args.steps,
        "wall_ms_per_token": round(wall_ms, 2),
        "gpu_busy_ms_per_token": round(busy_ms, 2),
        "pct_gpu_idle": round(100 * (1 - busy_ms / wall_ms), 1),
        "kernels_per_token": round(kernels),
        "launches_per_token": round(launches),
    }
    print(json.dumps(row))
    (out_dir / "profile_row.json").write_text(json.dumps(row))


if __name__ == "__main__":
    main()
