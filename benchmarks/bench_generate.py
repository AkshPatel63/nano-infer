"""Benchmark generation: TTFT, total time and decode tok/s.

Times nano-infer's naive generate() and Hugging Face's generate()
(with and without its KV cache) the same way, on the same device.
"""

import argparse
import statistics
import time

import torch
from transformers import GPT2LMHeadModel

from nanoinfer.generate import generate
from nanoinfer.models.gpt2 import GPT2Model
from nanoinfer.tokenizer import GPT2Tokenizer
from nanoinfer.utils import get_device

PROMPT = "The quick brown fox jumps over the lazy dog. Once upon a time"
HF_REPO = "openai-community/gpt2"


def sync(device):
    """Wait until the GPU has finished all queued work. Does nothing on CPU."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def measure(fn, device, warmup=2, repeats=5):
    """Run fn() `warmup` times untimed, then `repeats` times timed.

    Returns a list with the time of each timed run, in seconds.
    """
    for _ in range(warmup):
        fn()

    times = []
    for _ in range(repeats):
        sync(device)  # kitchen empty before we start
        start = time.perf_counter()
        fn()
        sync(device)  # wait for the cooking to finish
        times.append(time.perf_counter() - start)
    return times


def hf_generate(model, idx, n, use_cache, pad_id):
    """Greedy Hugging Face generate() that always makes exactly n new tokens."""
    return model.generate(
        idx,
        attention_mask=torch.ones_like(idx),  # no padding: every token is real
        max_new_tokens=n,
        min_new_tokens=n,  # never stop early at EOS
        do_sample=False,  # greedy
        use_cache=use_cache,
        pad_token_id=pad_id,  # GPT-2 has no pad token; silences a warning
    )


def bench(label, gen, device, n, warmup, repeats):
    """Time gen(1) for TTFT and gen(n) for total, print a report.

    Returns the decode tok/s.
    """
    ttft = measure(lambda: gen(1), device, warmup, repeats)
    total = measure(lambda: gen(n), device, warmup, repeats)

    ttft_med = statistics.median(ttft)
    total_med = statistics.median(total)
    decode_tps = (n - 1) / (total_med - ttft_med)

    print(f"\n== {label} ==")
    print("TTFT runs (ms): ", [round(t * 1000, 1) for t in ttft])
    print("total runs (s): ", [round(t, 3) for t in total])
    print(f"median TTFT:    {ttft_med * 1000:.1f} ms")
    print(f"median total:   {total_med:.3f} s")
    print(f"decode:         {decode_tps:.1f} tok/s")
    return decode_tps


def main():
    parser = argparse.ArgumentParser(description="Time generate() implementations.")
    parser.add_argument(
        "-d", "--device", default="cpu", choices=["auto", "cpu", "mps", "cuda"]
    )
    parser.add_argument("-n", "--new-tokens", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    device = get_device(args.device)
    tok = GPT2Tokenizer()
    model = GPT2Model.from_pretrained().to(device)
    hf = GPT2LMHeadModel.from_pretrained(HF_REPO, attn_implementation="eager")
    hf = hf.to(device).eval()
    idx = torch.tensor([tok.encode(PROMPT)], device=device)  # (1, T)
    n = args.new_tokens
    w, r = args.warmup, args.repeats

    print(
        f"device={device.type}  dtype=float32  batch=1  "
        f"prompt_len={idx.shape[1]}  new_tokens={n}  hf_attn=eager"
    )

    results = {}
    for use_cache in (False, True):
        label = "nano-infer cached" if use_cache else "nano-infer naive"
        results[label] = bench(
            label,
            lambda k, use_cache=use_cache: generate(
                model, idx, k, eos_id=None, use_cache=use_cache
            ),
            device,
            n,
            w,
            r,
        )
    for use_cache in (False, True):
        label = f"HF use_cache={use_cache}"
        results[label] = bench(
            label,
            lambda k, use_cache=use_cache: hf_generate(
                hf, idx, k, use_cache, tok.eot_id
            ),
            device,
            n,
            w,
            r,
        )

    print("\n== decode tok/s ==")
    for label, tps in results.items():
        print(f"{label:<20} {tps:6.1f}")


if __name__ == "__main__":
    main()
