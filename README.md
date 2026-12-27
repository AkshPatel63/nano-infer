# nano-infer

![tests](https://github.com/AkshPatel63/nano-infer/actions/workflows/tests.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)

An LLM inference engine built from scratch in PyTorch, focused on **speed and correctness**: every step is verified against Hugging Face `transformers`.

**Status: GPT-2 (124M) and Qwen3 (0.6B) with a KV cache and chat, both matching Hugging Face. Next: single-request speed on NVIDIA GPUs (static KV cache, CUDA graphs).**

## Correctness

Every model is checked against Hugging Face `transformers`, and every speedup has to keep the output identical:

- **GPT-2 (124M):** logits within 2.5e-4 in float32; 50-token greedy output identical on 5 prompts.
- **Qwen3 (0.6B):** logits bit-identical in float32 and bfloat16; 50-token greedy output identical on 3 prompts.

Reproduce with `uv run pytest -m slow`.

## Quickstart

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/AkshPatel63/nano-infer.git
cd nano-infer
uv sync

uv run nano-infer "The cat sat on the"                                # greedy
uv run nano-infer "Once upon a time," -n 60 -t 0.8 --top-p 0.9 -s 1   # sampling
uv run nano-infer -m qwen3 "What is the capital of France?"           # one Qwen3 reply
uv run nano-infer -m qwen3                                            # chat (empty line quits)
uv run nano-infer --help                                              # all options
```

The first run downloads GPT-2's weights (about 550 MB) and caches them.
Qwen3-0.6B's weights are about 1.5 GB.

## Tests

```bash
uv run pytest            # fast tests, run in CI on every push
uv run pytest -m slow    # full comparisons against Hugging Face (GPT-2 and Qwen3)
```

## Roadmap

- ✅ **GPT-2 from scratch, verified against Hugging Face** (v0.1.0)
  - ✅ Model, weight loading, logits match
  - ✅ Greedy generation matching Hugging Face, sampling (temperature, top-k, top-p), seeds
  - ✅ CLI and automatic device selection
- ✅ **Benchmarks + KV cache on GPT-2** (v0.2.0)
  - ✅ Benchmarks: time to first token, decode tokens/sec, per-token time vs. position, Hugging Face baseline
  - ✅ KV cache with prefill + decode, then preallocated buffers
  - ✅ Results on CPU, MPS, NVIDIA L4 and H100
- ✅ **Qwen3 0.6B, bit-exact vs. Hugging Face** (v0.3.0)
  - ✅ RMSNorm, RoPE, grouped-query attention with QK-norm, SwiGLU, tied embeddings
  - ✅ Chat template, KV cache for grouped-query attention, CLI chat
- ⬜ Single-request speed on NVIDIA GPUs: static KV cache, CUDA graphs, `torch.compile`
- ⬜ Chunked prefill + prefix caching
- ⬜ Batching, then continuous batching
- ⬜ OpenAI-compatible streaming server
- ⬜ Speculative decoding, quantization (with a KL-divergence / top-1 agreement check), Triton kernels
- ⬜ Paged KV cache

## Acknowledgements

Started from Sebastian Raschka's *[Build a Large Language Model (From Scratch)](https://github.com/rasbt/LLMs-from-scratch)*. Also inspired by Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT).

## License

[MIT](LICENSE)
