"""Qwen3-0.6B starting line: TTFT, decode tok/s, and % of speed of light.

nano-infer vs Hugging Face (eager, plus SDPA as a speed-only row), bf16,
batch 1, greedy. Also checks nano-infer's tokens against HF eager.
Appends one JSON row per engine to --out.
"""

import argparse
import json
import statistics
import time

import torch
from bench_generate import measure  # same folder: warmup, sync, time each run
from transformers import AutoModelForCausalLM

from nanoinfer.generate import generate
from nanoinfer.models.qwen3 import Qwen3Model
from nanoinfer.tokenizer import Qwen3Tokenizer

REPO = "Qwen/Qwen3-0.6B"
# A long-answer question, so 128 greedy tokens rarely end early at <|im_end|>.
MESSAGES = [{"role": "user", "content": "Explain how a CPU cache works, step by step."}]


def hf_generate(model, idx, n, pad_id, force_n=True):
    """Greedy HF generate(). force_n=True blocks EOS so exactly n tokens come out."""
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
    hf = {
        attn: AutoModelForCausalLM.from_pretrained(
            REPO, dtype=dtype, attn_implementation=attn
        )
        .to(device)
        .eval()
        for attn in ("eager", "sdpa")
    }

    # Speed of light: each decode step reads every weight once.
    # parameters() counts the tied embedding/lm_head matrix once.
    weight_bytes = sum(p.numel() * p.element_size() for p in nano.parameters())
    sol_tps = args.bandwidth * 1e9 / weight_bytes

    # Correctness: both stop naturally at EOS, then compare the new tokens.
    ours = generate(nano, idx, n, eos_id=tok.stop_ids)[0, T:].tolist()
    theirs = hf_generate(hf["eager"], idx, n, tok.endoftext_id, force_n=False)
    theirs = theirs[0, T:].tolist()
    identical = ours == theirs
    matched = first_mismatch(ours, theirs)

    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else device.type
    print(
        f"gpu={gpu}  dtype=bf16  batch=1  prompt_len={T}  new_tokens={n}  "
        f"weights={weight_bytes / 1e9:.2f} GB  speed_of_light={sol_tps:.0f} tok/s"
    )
    print(
        f"tokens identical to HF eager: {identical} "
        f"({matched}/{len(theirs)} match from the start)"
    )

    # Timing: EOS off on both sides, so every run makes exactly n tokens.
    engines = {
        "nano-infer": lambda k: generate(nano, idx, k, eos_id=None),
        "hf-eager": lambda k: hf_generate(hf["eager"], idx, k, tok.endoftext_id),
        "hf-sdpa": lambda k: hf_generate(hf["sdpa"], idx, k, tok.endoftext_id),
    }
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
                "matches_hf_eager": identical if name == "nano-infer" else None,
            }
            print(json.dumps(row))
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
