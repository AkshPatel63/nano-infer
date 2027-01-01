"""vLLM on the same Qwen3 test as bench_qwen3.py, as a baseline row.

bf16, batch 1, greedy, the same 24 chat-template token ids, 128 new tokens,
the same timing (TTFT = 1 token; decode = (n - 1) / (t(n) - t(1)), median).
Prefix caching is off: the same prompt runs 16+ times, and a cached prefill
would make TTFT look unfairly low. CUDA graphs are on (vLLM's default).
Runs in its own Modal image, because vLLM pins its own torch.
Appends one JSON row to --out.
"""

import argparse
import json
import statistics
import time

import torch
import vllm
from transformers import AutoModelForCausalLM
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

from nanoinfer.tokenizer import Qwen3Tokenizer

REPO = "Qwen/Qwen3-0.6B"
MESSAGES = [{"role": "user", "content": "Explain how a CPU cache works, step by step."}]


def median_seconds(fn, warmup, repeats):
    """Median wall time of fn() after warmup calls (generate() returns when done)."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def first_mismatch(a, b):
    """Index of the first differing token (= how many match from the start)."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def main():
    p = argparse.ArgumentParser(description="vLLM Qwen3 single-request baseline.")
    p.add_argument("-n", "--new-tokens", type=int, default=128)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--bandwidth", type=float, default=300.0, help="GPU GB/s (L4 300)")
    p.add_argument("--commit", default="unknown")
    p.add_argument("--out", default="benchmarks/results/ledger.jsonl")
    args = p.parse_args()
    n = args.new_tokens

    tok = Qwen3Tokenizer(REPO)
    ids = tok.encode(tok.apply_chat_template(MESSAGES))
    T = len(ids)

    # Reference tokens: HF eager, bf16, stops at EOS. Then free the GPU for vLLM.
    hf = AutoModelForCausalLM.from_pretrained(
        REPO, dtype=torch.bfloat16, attn_implementation="eager"
    )
    hf = hf.to("cuda").eval()
    weight_bytes = sum(p.numel() * p.element_size() for p in hf.parameters())
    sol_tps = args.bandwidth * 1e9 / weight_bytes
    idx = torch.tensor([ids], device="cuda")
    with torch.no_grad():
        out = hf.generate(
            idx,
            attention_mask=torch.ones_like(idx),
            max_new_tokens=n,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.endoftext_id,
        )
    theirs = out[0, T:].tolist()
    del hf, out
    torch.cuda.empty_cache()

    llm = LLM(
        model=REPO,
        dtype="bfloat16",
        max_model_len=512,  # 24 + 128 tokens is all we need
        enable_prefix_caching=False,  # fair TTFT: prefill every run
        skip_tokenizer_init=True,  # we pass token ids, and read token ids back
        gpu_memory_utilization=0.6,
        seed=0,
    )
    prompt = TokensPrompt(prompt_token_ids=ids)

    def gen(k, stop_at_eos=False):
        params = SamplingParams(
            temperature=0.0,  # greedy
            max_tokens=k,
            ignore_eos=not stop_at_eos,
            stop_token_ids=list(tok.stop_ids) if stop_at_eos else None,
            detokenize=False,
        )
        return list(
            llm.generate([prompt], params, use_tqdm=False)[0].outputs[0].token_ids
        )

    ours = gen(n, stop_at_eos=True)
    identical = ours == theirs
    print(
        f"vllm {vllm.__version__}  prompt_len={T}  new_tokens={n}  "
        f"speed_of_light={sol_tps:.0f} tok/s"
    )
    print(
        f"vllm tokens identical to HF eager: {identical} "
        f"({first_mismatch(ours, theirs)}/{len(theirs)} match from the start)"
    )

    # Timing: EOS off, so every run makes exactly n tokens.
    ttft = median_seconds(lambda: gen(1), args.warmup, args.repeats)
    total = median_seconds(lambda: gen(n), args.warmup, args.repeats)
    tps = (n - 1) / (total - ttft)

    row = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "commit": args.commit,
        "bench": "qwen3_single",
        "engine": "vllm",
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "dtype": "bf16",
        "batch": 1,
        "prompt_len": T,
        "new_tokens": n,
        "repeats": args.repeats,
        "ttft_ms": round(ttft * 1000, 1),
        "decode_tps": round(tps, 1),
        "pct_speed_of_light": round(100 * tps / sol_tps, 1),
        "matches_hf_eager": identical,
    }
    print(json.dumps(row))
    with open(args.out, "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
