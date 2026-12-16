"""Per-token decode cost: time of one step vs. position.

Three lines, all GPT-2 124M, batch 1:
  naive             one forward pass over the whole text (no cache)
  cached (cat)      the step-6 KV cache that grows with torch.cat
  cached (prealloc) the step-7 preallocated KV cache

Writes a CSV and a PNG chart to benchmarks/results/.
Run with --replot to redraw every chart from the saved CSVs without timing anything.
"""

import argparse
import csv
import statistics
import time
from pathlib import Path

import torch

from nanoinfer.kv_cache import KVCache
from nanoinfer.models.gpt2 import GPT2Model
from nanoinfer.utils import get_device

RESULTS_DIR = Path(__file__).parent / "results"
TITLE = "GPT-2 124M decode step time vs. position ({}, fp32, batch 1)"
# Same color for a line in both panels (matplotlib otherwise colors by draw order).
COLORS = {
    "naive": "tab:blue",
    "cached (cat)": "tab:orange",
    "cached (prealloc)": "tab:green",
}


class CatKVCache:
    """The step-6 cache, kept here only for comparison: torch.cat every step."""

    def __init__(self, n_layers):
        self.k = [None] * n_layers
        self.v = [None] * n_layers

    @property
    def length(self):
        return 0 if self.k[0] is None else self.k[0].shape[2]

    def update(self, layer_idx, k_new, v_new):
        if self.k[layer_idx] is None:
            self.k[layer_idx], self.v[layer_idx] = k_new, v_new
        else:
            self.k[layer_idx] = torch.cat([self.k[layer_idx], k_new], dim=2)
            self.v[layer_idx] = torch.cat([self.v[layer_idx], v_new], dim=2)
        return self.k[layer_idx], self.v[layer_idx]


def sync(device):
    """Wait until the GPU has finished all queued work. Does nothing on CPU."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def timed(fn, device):
    """Run fn() once and return (result, milliseconds)."""
    sync(device)
    start = time.perf_counter()
    out = fn()
    sync(device)
    return out, (time.perf_counter() - start) * 1000


@torch.no_grad()
def decode_sweep(model, make_cache, prompt, max_len, device):
    """Prefill the prompt, then decode until the cache is full.

    Returns a list of (position, ms) for every decode step.
    position = tokens already cached when the step starts (L).
    """
    cache = make_cache()
    logits = model(prompt, cache=cache)
    next_id = logits[:, -1:].argmax(dim=-1)  # (1, 1)
    times = []
    while cache.length < max_len:
        pos = cache.length
        logits, ms = timed(lambda nid=next_id: model(nid, cache=cache), device)
        times.append((pos, ms))
        next_id = logits[:, -1:].argmax(dim=-1)
    return times


def cached_lines(model, makers, prompt, max_len, device, repeats):
    """Interleaved sweeps: each round runs one sweep of every cache, so a slow
    period on the machine hits all lines about equally. Median per position."""
    for make_cache in makers.values():  # one warm-up sweep each
        decode_sweep(model, make_cache, prompt, max_len, device)
    sweeps = {name: [] for name in makers}
    for _ in range(repeats):
        for name, make_cache in makers.items():
            sweeps[name].append(
                decode_sweep(model, make_cache, prompt, max_len, device)
            )
    return {
        name: [
            (steps[0][0], statistics.median(ms for _, ms in steps))
            for steps in zip(*runs)
        ]
        for name, runs in sweeps.items()
    }


@torch.no_grad()
def naive_line(model, tokens, positions, device, repeats):
    """Naive step at position L = one forward pass over L + 1 tokens."""
    points = []
    for pos in positions:
        idx = tokens[:, : pos + 1]
        model(idx)  # warm-up for this shape
        runs = [timed(lambda x=idx: model(x), device)[1] for _ in range(repeats)]
        points.append((pos, statistics.median(runs)))
        print(f"  naive L={pos:4d}: {points[-1][1]:7.1f} ms")
    return points


def smooth(points, window):
    """Median of every `window` consecutive points (removes single-step spikes)."""
    out = []
    for i in range(0, len(points), window):
        chunk = points[i : i + window]
        mid_pos = chunk[len(chunk) // 2][0]
        out.append((mid_pos, statistics.median(ms for _, ms in chunk)))
    return out


def save_csv(lines, path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["line", "position", "ms"])
        for name, points in lines.items():
            for pos, ms in points:
                writer.writerow([name, pos, f"{ms:.3f}"])


def load_csv(path):
    """Inverse of save_csv: rebuild {line name: [(position, ms), ...]}."""
    lines = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            point = (int(row["position"]), float(row["ms"]))
            lines.setdefault(row["line"], []).append(point)
    return lines


def save_plot(lines, window, title, path):
    import matplotlib.pyplot as plt  # only needed for the chart

    fig, (ax_all, ax_cached) = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, points in lines.items():
        pts = points if name == "naive" else smooth(points, window)
        xs, ys = zip(*pts)
        marker = "o" if name == "naive" else None
        ax_all.plot(xs, ys, label=name, color=COLORS[name], marker=marker)
        if name != "naive":
            ax_cached.plot(xs, ys, label=name, color=COLORS[name])

    ax_all.set_title("All three")
    ax_cached.set_title("Cached only (zoomed)")
    for ax in (ax_all, ax_cached):
        ax.set_xlabel("position L (tokens already in the text)")
        ax.set_ylabel("time per decode step (ms)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description="Time one decode step vs. position.")
    parser.add_argument(
        "-d", "--device", default="cpu", choices=["auto", "cpu", "mps", "cuda"]
    )
    parser.add_argument("--prompt-len", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--naive-every", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument(
        "--replot", action="store_true", help="redraw charts from saved CSVs, no timing"
    )
    args = parser.parse_args()

    if args.replot:
        for csv_path in sorted(RESULTS_DIR.glob("per_token_*.csv")):
            device_name = csv_path.stem.removeprefix("per_token_")
            png_path = csv_path.with_suffix(".png")
            title = TITLE.format(device_name)
            save_plot(load_csv(csv_path), args.window, title, png_path)
            print(f"redrew {png_path}")
        return

    device = get_device(args.device)
    model = GPT2Model.from_pretrained().to(device)
    n_layers = model.cfg.n_layers
    max_len = min(args.max_len, model.cfg.context_length)

    torch.manual_seed(0)  # same random token ids every run
    tokens = torch.randint(0, model.cfg.vocab_size, (1, max_len), device=device)
    prompt = tokens[:, : args.prompt_len]

    print(f"device={device.type}  dtype=float32  batch=1  max_len={max_len}")

    lines = {}
    print("naive ...")
    positions = list(range(args.prompt_len, max_len, args.naive_every))
    lines["naive"] = naive_line(model, tokens, positions, device, args.repeats)

    print("cached (cat + prealloc, interleaved) ...")
    makers = {
        "cached (cat)": lambda: CatKVCache(n_layers),
        "cached (prealloc)": lambda: KVCache(n_layers, max_len),
    }
    lines.update(cached_lines(model, makers, prompt, max_len, device, args.repeats))

    for name in ("cached (cat)", "cached (prealloc)"):
        pts = lines[name]
        print(f"{name:<18} first {pts[0][1]:.1f} ms   last {pts[-1][1]:.1f} ms")

    RESULTS_DIR.mkdir(exist_ok=True)
    stem = RESULTS_DIR / f"per_token_{device.type}"
    save_csv(lines, stem.with_suffix(".csv"))
    title = TITLE.format(device.type)
    save_plot(lines, args.window, title, stem.with_suffix(".png"))
    print(f"wrote {stem}.csv and {stem}.png")


if __name__ == "__main__":
    main()
