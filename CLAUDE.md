# nano-infer

From-scratch LLM inference engine in PyTorch (GPT-2, Qwen3-0.6B), verified against
Hugging Face at every step. Learning project for inference/ML-systems roles.

## Rules
- I type all code myself: src/, tests/, scripts/, CI, pyproject. Do NOT write or edit
  code files. Give code in chat (theory first), explain bugs, suggest minimal diffs.
- Docs (README, .md files) only when I ask. Ask before creating a new .md.
- Never run `git commit` or `git push`. I do that. Show the message and files first.
- One file per commit; the source change goes before its test.
- Commit messages: plain imperative summary, no prefixes like `feat:` or `chore:`.
  Perf/benchmark commits put numbers (tok/s, hardware, dtype) in the body.
- Run `uv run ruff format` and `uv run ruff check` before committing.
- README stays short: status only, no benchmark numbers (those go in the blog).

## Commands
- Install: `uv sync`
- Fast tests: `uv run pytest`  (CI runs `uv run pytest -m "not slow"`)
- Slow tests (download weights, compare against HF): `uv run pytest -m slow`
- Single test: `uv run pytest tests/test_qwen3.py::test_rmsnorm_matches_hf`
- After editing pyproject.toml, run `uv lock`, or `uv sync --locked` fails in CI.

## Hardware
- MacBook Air M3, 16 GB: code + CPU correctness tests only. No MPS work.
- All GPU work runs on Modal (L4 by default, H100 only for headline runs).
  GPU runs are scripts that start, measure, write JSON, and exit; never leave a GPU idle.
- Logits-match tests run on CPU in float32.

## Gotchas
- Never commit model weights; always download from the Hugging Face Hub.
- `transformers` is for tests/comparison only. Never import it in src/.
- Qwen3: rope_theta is 1e6 (HF's `Qwen3Config()` default is 10000). HF `generate`
  samples by default; pass `do_sample=False, temperature=None, top_p=None, top_k=None`.
- Every speedup must keep greedy output identical to HF in fp32. In bf16, a change
  of kernel or matmul shape can flip a near tie (top-2 logits within one bf16 step,
  e.g. 0.125 near 20): a split is allowed only there. `bench_qwen3.py` checks both
  and records `matches_hf_fp32`, `bf16_split_at`, `bf16_near_tie`.
- Benchmarks: predict first (napkin math), warm up, call `torch.cuda.synchronize()`
  before reading the clock, report the median, record GPU/dtype/prompt length/
  output length/batch size.
- Linux installs CPU-only PyTorch (see [tool.uv.sources] in pyproject.toml), so Modal
  images must install a CUDA build of PyTorch.
