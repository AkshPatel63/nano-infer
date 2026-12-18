# nano-infer

From-scratch LLM inference engine in PyTorch (GPT-2, then Qwen3-0.6B), verified
against Hugging Face at every step. Learning project for inference/ML-systems roles.

## Rules
- I write the core model code myself (src/nanoinfer/models/, layers.py, attention,
  sampling, KV cache). Do NOT write or rewrite it. Explain bugs, suggest minimal diffs.
- Repo plumbing (CI, pyproject, scripts, benchmark plotting, docs) is fine to write.
- Never run `git commit` or `git push`. I do that. You may suggest commit messages.
- Commit messages: plain imperative summary, no prefixes like `feat:` or `chore:`.
  Perf/benchmark commits put numbers (tok/s, hardware, dtype) in the body.
- Ask before touching more than 2 files.

## Commands
- Install: `uv sync`
- Fast tests: `uv run pytest`  (CI runs `uv run pytest -m "not slow"`)
- Slow tests (download weights): `uv run pytest -m slow`
- Single test: `uv run pytest tests/test_smoke.py::test_package_imports`
- After editing pyproject.toml, run `uv lock`, or `uv sync --locked` fails in CI.

## Hardware
- MacBook Air M3, 16 GB: use `mps` or `cpu`. No CUDA locally.
- CUDA, Triton and real benchmarks run on rented GPUs (scripts/gpu_setup.sh).
- Logits-match tests run on CPU in float32 (MPS is not precise enough for 1e-4).

## Gotchas
- Never commit model weights; always download from the Hugging Face Hub.
- `transformers` is a dev dependency for tests/comparison only. Never import it in src/.
- Benchmarks: warm up first, call `torch.cuda.synchronize()` before reading the clock,
  report the median, record hardware/dtype/prompt length/output length/batch size.
- Linux installs CPU-only PyTorch (see [tool.uv.sources] in pyproject.toml).
