"""Run the benchmarks on a CUDA GPU with Modal.

Usage (from the repo root):
    uv run modal run benchmarks/modal_bench.py::main              # M2 GPT-2 benchmarks, L4
    uv run modal run benchmarks/modal_bench.py::main --gpu H100   # same, on an H100
    uv run modal run benchmarks/modal_bench.py::qwen3_main        # Qwen3 starting line, L4
    uv run modal run benchmarks/modal_bench.py::qwen3_main --gpu H100 --bandwidth 3350
    uv run modal run benchmarks/modal_bench.py::compare_cpu       # default vs 4 reserved CPUs
    uv run modal run benchmarks/modal_bench.py::smoke             # check the image only
    uv run modal run benchmarks/modal_bench.py::profile_main     # profile Qwen3 decode, L4
    uv run modal run benchmarks/modal_bench.py::profile_main --engine graph  # CUDA graph
    uv run modal run benchmarks/modal_bench.py::vllm_main         # vLLM baseline, L4
"""

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent

app = modal.App("nano-infer-bench")

# Bake Qwen3-0.6B (1.5 GB): weights, config, generation config, tokenizer.
BAKE_QWEN3 = (
    'python -c "from huggingface_hub import hf_hub_download; '
    "[hf_hub_download('Qwen/Qwen3-0.6B', f) for f in "
    "('model.safetensors', 'config.json', 'generation_config.json', "
    "'tokenizer.json', 'tokenizer_config.json')]\""
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    # Plain PyPI torch: the Linux wheels include CUDA (our uv.lock pins CPU-only on Linux).
    .pip_install(
        "torch==2.15.0",
        "tiktoken==0.14.0",
        "safetensors",
        "huggingface-hub",
        "transformers==5.22.2",
        "matplotlib",
    )
    # Bake the GPT-2 weights into the image so runs don't re-download 500 MB.
    .run_commands(
        'python -c "from huggingface_hub import hf_hub_download; '
        "[hf_hub_download('openai-community/gpt2', f) for f in "
        "('model.safetensors', 'config.json', 'generation_config.json')]\""
    )
    .run_commands(BAKE_QWEN3)
    # torch.compile's Triton kernels need a C compiler for their launcher stubs.
    .apt_install("gcc")
    # Runtime is offline: the weights must come from the image, not the Hub.
    # Code goes last: added at run time, so code edits don't rebuild the layers above.
    .env({"PYTHONPATH": "/root", "HF_HUB_OFFLINE": "1"})
    .add_local_python_source("nanoinfer")
    .add_local_dir(ROOT / "benchmarks", remote_path="/root/benchmarks")
)

# vLLM gets its own image: it pins its own torch. The row records its version.
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.36.0", "tiktoken")
    .run_commands(BAKE_QWEN3)
    .env({"PYTHONPATH": "/root", "HF_HUB_OFFLINE": "1"})
    .add_local_python_source("nanoinfer")
    .add_local_dir(ROOT / "benchmarks", remote_path="/root/benchmarks")
)


@app.function(image=image, gpu="L4", timeout=30 * 60)
def smoke():
    """Check the image: CUDA torch, the right GPU, our model loads from the baked-in weights."""
    import torch

    from nanoinfer.models.gpt2 import GPT2Model

    print("torch", torch.__version__, "| CUDA", torch.version.cuda)
    print("cuda available:", torch.cuda.is_available())
    print("gpu:", torch.cuda.get_device_name(0))

    model = GPT2Model.from_pretrained().to("cuda")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"loaded GPT-2: {n_params / 1e6:.1f}M params")


@app.function(image=image, gpu="L4", timeout=30 * 60)
def bench():
    """Run both M2 benchmarks on the GPU and return the per-token result files."""
    import subprocess
    from pathlib import Path

    subprocess.run(["nvidia-smi"], check=True)  # record the hardware
    # The CPU sets the speed when launch-bound, so record which one we got.
    subprocess.run("lscpu | grep -E 'Model name|^CPU\\(s\\)'", shell=True, check=False)
    for script in ("bench_generate.py", "bench_per_token.py"):
        subprocess.run(
            ["python", f"/root/benchmarks/{script}", "-d", "cuda"], check=True
        )

    results = Path("/root/benchmarks/results")
    return {p.name: p.read_bytes() for p in results.glob("per_token_cuda.*")}


@app.function(image=image, gpu="L4", timeout=10 * 60)
def quick(label):
    """Only bench_generate: a fast tok/s check for CPU-share experiments."""
    import subprocess

    print(f"\n######## {label} ########")
    # CPU model and cores, plus the container's CPU limit (may be hidden by the sandbox).
    subprocess.run(
        "lscpu | grep -E 'Model name|^CPU\\(s\\)'; cat /sys/fs/cgroup/cpu.max",
        shell=True,
        check=False,
    )
    subprocess.run(
        ["python", "/root/benchmarks/bench_generate.py", "-d", "cuda"], check=True
    )


@app.function(image=image, gpu="L4", timeout=30 * 60)
def qwen3(commit: str, bandwidth: float):
    """Qwen3 starting-line benchmark; returns the new ledger rows."""
    import subprocess

    subprocess.run(["nvidia-smi"], check=True)  # record the hardware
    subprocess.run("lscpu | grep -E 'Model name|^CPU\\(s\\)'", shell=True, check=False)
    subprocess.run(
        [
            "python",
            "/root/benchmarks/bench_qwen3.py",
            "-d",
            "cuda",
            "--commit",
            commit,
            "--bandwidth",
            str(bandwidth),
            "--out",
            "/tmp/rows.jsonl",
        ],
        check=True,
    )
    with open("/tmp/rows.jsonl") as f:
        return f.read()


@app.function(image=vllm_image, gpu="L4", timeout=30 * 60)
def vllm_qwen3(commit: str, bandwidth: float):
    """vLLM on the Qwen3 test; returns the new ledger row."""
    import subprocess

    subprocess.run(["nvidia-smi"], check=True)
    subprocess.run("lscpu | grep -E 'Model name|^CPU\\(s\\)'", shell=True, check=False)
    subprocess.run(
        [
            "python",
            "/root/benchmarks/bench_vllm.py",
            "--commit",
            commit,
            "--bandwidth",
            str(bandwidth),
            "--out",
            "/tmp/rows.jsonl",
        ],
        check=True,
    )
    with open("/tmp/rows.jsonl") as f:
        return f.read()


@app.local_entrypoint()
def main(gpu: str = "L4"):
    files = bench.with_options(gpu=gpu).remote()
    out_dir = ROOT / "benchmarks" / "results"
    # L4 keeps the original names; other GPUs get a suffix so nothing is overwritten.
    suffix = "" if gpu == "L4" else f"_{gpu.lower()}"
    for name, data in files.items():
        path = out_dir / name.replace("cuda", f"cuda{suffix}")
        path.write_bytes(data)
        print("saved", path)


@app.local_entrypoint()
def compare_cpu(gpu: str = "L4", cpu: float = 4.0, rounds: int = 2):
    """Same GPU, default CPU share vs. `cpu` reserved cores, back to back."""
    for r in range(1, rounds + 1):
        quick.with_options(gpu=gpu).remote(f"{gpu}, default CPU, round {r}")
        quick.with_options(gpu=gpu, cpu=cpu).remote(f"{gpu}, cpu={cpu}, round {r}")


@app.local_entrypoint()
def qwen3_main(gpu: str = "L4", bandwidth: float = 300.0):
    """Run the Qwen3 benchmark on `gpu`, append the rows to results/ledger.jsonl."""
    import subprocess

    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    rows = qwen3.with_options(gpu=gpu).remote(commit, bandwidth)
    ledger = ROOT / "benchmarks" / "results" / "ledger.jsonl"
    with open(ledger, "a") as f:
        f.write(rows)
    print(rows)
    print("appended to", ledger)


@app.function(image=image, gpu="L4", timeout=20 * 60)
def profile_qwen3(commit: str, engine: str = "eager"):
    """Profile Qwen3 decode on the GPU; returns the trace, table and summary row."""
    import subprocess
    from pathlib import Path

    subprocess.run(["nvidia-smi"], check=True)
    subprocess.run(
        [
            "python",
            "/root/benchmarks/profile_qwen3.py",
            "-d",
            "cuda",
            "--commit",
            commit,
            "--engine",
            engine,
            "--out-dir",
            "/tmp/prof",
        ],
        check=True,
    )
    return {p.name: p.read_bytes() for p in Path("/tmp/prof").iterdir()}


@app.local_entrypoint()
def profile_main(gpu: str = "L4", engine: str = "eager"):
    """Profile Qwen3 decode on `gpu`; save the trace + table, append the row to the ledger."""
    import subprocess

    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    files = profile_qwen3.with_options(gpu=gpu).remote(commit, engine)
    out_dir = ROOT / "benchmarks" / "results"
    row = files.pop("profile_row.json").decode()
    with open(out_dir / "ledger.jsonl", "a") as f:
        f.write(row + "\n")
    # L4 keeps the plain names; other GPUs get a suffix so nothing is overwritten
    # ("H100!" = an H100 that Modal may not upgrade to an H200).
    suffix = "" if gpu == "L4" else "_" + gpu.rstrip("!").lower()
    for name, data in files.items():
        path = out_dir / name
        path = path.with_name(path.stem + suffix + path.suffix)
        path.write_bytes(data)
        print("saved", path)
    print(row)


@app.local_entrypoint()
def vllm_main(gpu: str = "L4", bandwidth: float = 300.0):
    """Run the vLLM baseline on `gpu`, append its row to results/ledger.jsonl."""
    import subprocess

    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    rows = vllm_qwen3.with_options(gpu=gpu).remote(commit, bandwidth)
    ledger = ROOT / "benchmarks" / "results" / "ledger.jsonl"
    with open(ledger, "a") as f:
        f.write(rows)
    print(rows)
    print("appended to", ledger)
