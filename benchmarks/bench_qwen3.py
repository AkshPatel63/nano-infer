"""Qwen3-0.6B starting line: TTFT, decode tok/s, and % of speed of light.

nano-infer (dynamic, static cache, CUDA graph, CUDA graph + torch.compile
fusion) vs Hugging Face (eager; SDPA and static cache + compile as speed-only
rows), bf16, batch 1, greedy. Checks nano-infer's tokens against HF eager:
exactly in fp32, and in bf16 any split must be a near tie (top-2 gap <= one
bf16 step).
Appends one JSON row per engine to --out.
"""

import argparse
import json
import math
import statistics
import time

import torch
from bench_generate import measure  # same folder: warmup, sync, time each run
from transformers import AutoModelForCausalLM

from nanoinfer.cuda_graph import DecodeGraph
from nanoinfer.generate import generate
from nanoinfer.models.qwen3 import Qwen3Model
from nanoinfer.tokenizer import Qwen3Tokenizer

REPO = "Qwen/Qwen3-0.6B"
# A long-answer question, so 128 greedy tokens rarely end early at <|im_end|>.
MESSAGES = [{"role": "user", "content": "Explain how a CPU cache works, step by step."}]
NANO_ENGINES = (
    "nano-infer",
    "nano-infer-static",
    "nano-infer-graph",
    "nano-infer-graph-compile",
)
GRAPH_ENGINES = NANO_ENGINES[2:]


def build_graphs(model, max_len):
    """One DecodeGraph per graph engine, built once like a server at startup.

    graph-compile captures torch.compile's forward (default mode: fused Triton
    kernels, no cudagraphs of its own), so the only change from graph is fusion.
    Prefill stays eager: generate() runs it with the plain model.
    """
    graphs = {}
    for name in GRAPH_ENGINES:
        fwd = torch.compile(model) if name.endswith("compile") else model
        t0 = time.perf_counter()
        graphs[name] = DecodeGraph(fwd, batch=1, max_len=max_len)
        torch.cuda.synchronize()
        build_s = time.perf_counter() - t0
        print(f"{name} build (compile + warm-up + capture): {build_s:.1f} s")
    return graphs


def nano_kwargs(name, graphs):
    """generate() options for each nano-infer engine."""
    if name in GRAPH_ENGINES:
        return {"cuda_graph": graphs[name]}
    return {"nano-infer": {}, "nano-infer-static": {"static_cache": True}}[name]


def hf_generate(model, idx, n, pad_id, force_n=True, **kwargs):
    """Greedy HF generate(). force_n=True blocks EOS so exactly n tokens come out.

    kwargs go to generate(): cache_implementation="static" is HF's fast path,
    which also compiles the forward (torch.compile, mode="reduce-overhead").
    """
    return model.generate(
        idx,
        attention_mask=torch.ones_like(idx),  # no padding: every token is real
        max_new_tokens=n,
        min_new_tokens=n if force_n else 0,
        do_sample=False,  # greedy; the None's silence Qwen3's sampling defaults
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=pad_id,
        **kwargs,
    )


def time_engine(gen, device, n, warmup, repeats):
    """Median TTFT (gen 1 token) and decode tok/s from gen n tokens."""
    ttft = statistics.median(measure(lambda: gen(1), device, warmup, repeats))
    total = statistics.median(measure(lambda: gen(n), device, warmup, repeats))
    return ttft, (n - 1) / (total - ttft)


def first_mismatch(a, b):
    """Index of the first differing token (= how many match from the start)."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def bf16_step(x):
    """Gap between neighbouring bf16 numbers near x (8 significant bits).

    0.125 for logits between 16 and 32: two tokens that close can swap places
    when a different kernel sums in a different order.
    """
    return 2.0 ** (math.floor(math.log2(abs(x))) - 7)


@torch.no_grad()
def check_tokens(model, idx, n, stop_ids, theirs, **kwargs):
    """Greedy tokens vs HF's. A split must be a near tie: top-2 gap <= one bf16 step.

    The gap comes from one full pass (no cache) over the prompt + shared tokens.
    """
    T = idx.shape[1]
    ours = generate(model, idx, n, eos_id=stop_ids, **kwargs)
    ours = ours[0, T:].tolist()
    k = first_mismatch(ours, theirs)
    result = {"identical": ours == theirs, "split_at": None, "near_tie": None}
    result["tokens"] = ours
    if result["identical"]:
        return result
    result["split_at"] = k
    if k >= min(len(ours), len(theirs)):  # same tokens, one stopped earlier
        result["near_tie"] = False
        return result
    prefix = torch.cat([idx, torch.tensor([theirs[:k]], device=idx.device)], dim=1)
    top = model(prefix)[0, -1].float().topk(2)
    gap = (top.values[0] - top.values[1]).item()
    step = bf16_step(top.values[0].item())
    result["near_tie"] = gap <= step
    print(
        f"  split at new token {k}: HF {theirs[k]}, ours {ours[k]}; "
        f"top-2 logits {[round(v, 3) for v in top.values.tolist()]}, "
        f"gap {gap:.3f} vs bf16 step {step:.3f} -> near tie: {result['near_tie']}"
    )
    return result


def main():
    p = argparse.ArgumentParser(description="Qwen3 single-request benchmark.")
    p.add_argument("-d", "--device", default="cuda")
    p.add_argument("-n", "--new-tokens", type=int, default=128)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--bandwidth", type=float, default=300.0, help="GPU GB/s (L4 300)")
    p.add_argument("--commit", default="unknown")
    p.add_argument("--out", default="benchmarks/results/ledger.jsonl")
    args = p.parse_args()

    device = torch.device(args.device)
    dtype = torch.bfloat16
    tok = Qwen3Tokenizer(REPO)
    prompt = tok.apply_chat_template(MESSAGES)
    idx = torch.tensor([tok.encode(prompt)], device=device)  # (1, T)
    T, n = idx.shape[1], args.new_tokens

    nano = Qwen3Model.from_pretrained(REPO, dtype=dtype).to(device)
    # "static": its own copy, because compiling changes the model it runs on
    hf = {
        name: AutoModelForCausalLM.from_pretrained(
            REPO, dtype=dtype, attn_implementation=attn
        )
        .to(device)
        .eval()
        for name, attn in (("eager", "eager"), ("sdpa", "sdpa"), ("static", "sdpa"))
    }

    # Speed of light: each decode step reads every weight once.
    # parameters() counts the tied embedding/lm_head matrix once.
    weight_bytes = sum(p.numel() * p.element_size() for p in nano.parameters())
    sol_tps = args.bandwidth * 1e9 / weight_bytes

    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else device.type
    print(
        f"gpu={gpu}  dtype=bf16  batch=1  prompt_len={T}  new_tokens={n}  "
        f"weights={weight_bytes / 1e9:.2f} GB  speed_of_light={sol_tps:.0f} tok/s"
    )

    # Correctness, fp32: rounding steps are ~1e-6 near 20, so a tie can't flip.
    # Tokens must match HF exactly; a split here is a real bug.
    nano32 = Qwen3Model.from_pretrained(REPO, dtype=torch.float32).to(device)
    hf32 = AutoModelForCausalLM.from_pretrained(
        REPO, dtype=torch.float32, attn_implementation="eager"
    )
    hf32 = hf32.to(device).eval()
    theirs32 = hf_generate(hf32, idx, n, tok.endoftext_id, force_n=False)
    theirs32 = theirs32[0, T:].tolist()
    graphs32 = build_graphs(nano32, max_len=T + n)
    fp32 = {}
    for name in NANO_ENGINES:
        print(f"{name} fp32:")
        kw = nano_kwargs(name, graphs32)
        fp32[name] = check_tokens(nano32, idx, n, tok.stop_ids, theirs32, **kw)
        print(f"  identical to HF eager: {fp32[name]['identical']}")
    del nano32, hf32, graphs32
    torch.cuda.empty_cache()

    # Built once, like a server would at startup: not in the timing.
    graphs = build_graphs(nano, max_len=T + n)

    # Correctness, bf16: both stop naturally at EOS. A split is allowed only
    # where the top two tokens were within one bf16 step (a near tie).
    theirs = hf_generate(hf["eager"], idx, n, tok.endoftext_id, force_n=False)
    theirs = theirs[0, T:].tolist()
    bf16 = {}
    for name in NANO_ENGINES:
        print(f"{name} bf16:")
        kw = nano_kwargs(name, graphs)
        bf16[name] = check_tokens(nano, idx, n, tok.stop_ids, theirs, **kw)
        print(f"  identical to HF eager: {bf16[name]['identical']}")
    # the graph replays the static path's exact kernels: must be bit-identical
    for dt, res in (("fp32", fp32), ("bf16", bf16)):
        same = res["nano-infer-graph"]["tokens"] == res["nano-infer-static"]["tokens"]
        print(f"graph tokens == static tokens ({dt}): {same}")

    # HF's fast path, bf16: first call compiles. Tokens vs HF eager, for reference.
    t0 = time.perf_counter()
    hf_static = hf_generate(
        hf["static"],
        idx,
        n,
        tok.endoftext_id,
        force_n=False,
        cache_implementation="static",
    )[0, T:].tolist()
    print(f"hf-static-compile first call (compile): {time.perf_counter() - t0:.1f} s")
    print(
        f"hf-static-compile tokens identical to HF eager: {hf_static == theirs} "
        f"({first_mismatch(hf_static, theirs)}/{len(theirs)} match from the start)"
    )

    # Timing: EOS off on both sides, so every run makes exactly n tokens.
    def nano_gen(name):
        kw = nano_kwargs(name, graphs)
        return lambda k: generate(nano, idx, k, eos_id=None, **kw)

    engines = {name: nano_gen(name) for name in NANO_ENGINES}
    engines["hf-eager"] = lambda k: hf_generate(hf["eager"], idx, k, tok.endoftext_id)
    engines["hf-sdpa"] = lambda k: hf_generate(hf["sdpa"], idx, k, tok.endoftext_id)
    engines["hf-static-compile"] = lambda k: hf_generate(
        hf["static"], idx, k, tok.endoftext_id, cache_implementation="static"
    )
    with open(args.out, "a") as f:
        for name, gen in engines.items():
            ttft, tps = time_engine(gen, device, n, args.warmup, args.repeats)
            row = {
                "date": time.strftime("%Y-%m-%d %H:%M"),
                "commit": args.commit,
                "bench": "qwen3_single",
                "engine": name,
                "gpu": gpu,
                "torch": torch.__version__,
                "dtype": "bf16",
                "batch": 1,
                "prompt_len": T,
                "new_tokens": n,
                "repeats": args.repeats,
                "ttft_ms": round(ttft * 1000, 1),
                "decode_tps": round(tps, 1),
                "pct_speed_of_light": round(100 * tps / sol_tps, 1),
            }
            if name in NANO_ENGINES:  # HF rows have no correctness fields
                row["matches_hf_fp32"] = fp32[name]["identical"]
                row["matches_hf_eager"] = bf16[name]["identical"]
                row["bf16_split_at"] = bf16[name]["split_at"]
                row["bf16_near_tie"] = bf16[name]["near_tie"]
            print(json.dumps(row))
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
