"""
plot_results.py - draw the report graphs from every results*.csv in this folder

Usage:  python plot_results.py
Output: graphs/*.png

It reads ALL files named results*.csv, so the group can put their results together:
    results_cuda.csv   (from bench_cuda.py)
    results_omp.csv, results_mpi.csv, results_seq.csv  (teammates)
Every file must have the columns:
    version,n,bytes,workers,time_s,checksum,correct
where version is e.g. seq, omp, mpi, cuda_kernel, cuda_total, cuda_simple
and workers is the number of threads (OpenMP), processes (MPI) or threads per block (CUDA).

Speedup = T_sequential / T_parallel, both on the same dataset.
Each point is one dataset (a SuiteSparse matrix), placed at its size in MB.
"""
import csv
import glob
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "seq": "Sequential (CPU)",
    "omp": "OpenMP",
    "mpi": "MPI",
    "cuda_kernel": "CUDA optimised (kernel)",
    "cuda_total": "CUDA optimised (incl. copy)",
    "cuda_simple": "CUDA simple",
}
WORKER_NAME = {"omp": "threads", "mpi": "processes",
               "cuda_kernel": "threads/block", "cuda_total": "threads/block",
               "cuda_simple": "threads/block"}


def load():
    data = defaultdict(lambda: defaultdict(dict))     # data[version][workers][(n, dataset)] = time
    for path in glob.glob("results*.csv"):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                # times below the timer resolution are saved as 0.0 -> cannot be used for speedup
                if float(row["time_s"]) <= 0:
                    continue
                key = (int(row["n"]), row.get("dataset", ""))
                data[row["version"]][int(row["workers"])][key] = float(row["time_s"])
    return data


def seq_times(data):
    times = {}
    for by_n in data["seq"].values():
        for n, t in by_n.items():
            times.setdefault(n, []).append(t)
    return {n: sorted(ts)[len(ts) // 2] for n, ts in times.items()}


def best_config(by_workers):
    """For each n, the fastest worker setting."""
    best = {}
    for w, by_n in by_workers.items():
        for n, t in by_n.items():
            if n not in best or t < best[n][0]:
                best[n] = (t, w)
    return best


def mb(key):
    n = key[0] if isinstance(key, tuple) else key
    return n * n * 8 / 2**20


def finish(ax, title, xlabel, ylabel, path, logx=True, logy=False):
    ax.set_title(title, fontsize=13, weight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print("saved", path)


def main():
    data = load()
    if "seq" not in data:
        raise SystemExit("No sequential results found (version 'seq').")
    os.makedirs("graphs", exist_ok=True)
    tseq = seq_times(data)
    parallel = [v for v in LABELS if v in data and v != "seq"]

    # 1. Execution time vs dataset size
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ns = sorted(tseq)
    ax.plot([mb(n) for n in ns], [tseq[n] for n in ns], "k-", lw=2, label=LABELS["seq"])
    for v in parallel:
        best = best_config(data[v])
        ns = sorted(best)
        ax.plot([mb(n) for n in ns], [best[n][0] for n in ns], label=LABELS[v] + " (best setting)")
    finish(ax, "Execution time vs dataset size", "Dataset size (MB, log scale)",
           "Time (s, log scale)", "graphs/1_time_vs_size.png", logy=True)

    # 2. Speedup vs dataset size, every version against sequential
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for v in parallel:
        best = best_config(data[v])
        ns = [n for n in sorted(best) if n in tseq]
        ax.plot([mb(n) for n in ns], [tseq[n] / best[n][0] for n in ns],
                label=LABELS[v] + " (best setting)")
    ax.axhline(1, color="gray", ls="--", lw=1, label="No speedup (1x)")
    finish(ax, "Speedup over sequential vs dataset size", "Dataset size (MB, log scale)",
           "Speedup (x)", "graphs/2_speedup_vs_size.png")

    # 3. Effect of the worker setting (threads / processes / block size), per version
    for v in parallel:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for w in sorted(data[v]):
            ns = [n for n in sorted(data[v][w]) if n in tseq]
            ax.plot([mb(n) for n in ns], [tseq[n] / data[v][w][n] for n in ns],
                    label=f"{w} {WORKER_NAME.get(v, 'workers')}")
        ax.axhline(1, color="gray", ls="--", lw=1)
        finish(ax, f"{LABELS[v]}: speedup by {WORKER_NAME.get(v, 'setting')}",
               "Dataset size (MB, log scale)", "Speedup (x)", f"graphs/3_{v}_by_setting.png")

    # 4. Speedup at the largest size every version shares, by setting
    common = set(tseq)
    for v in parallel:
        common &= {n for by_n in data[v].values() for n in by_n}
    if common:
        n = max(common)
        label = f"{n[1]}, n = {n[0]}" if n[1] else f"n = {n[0]}"
        fig, ax = plt.subplots(figsize=(9, 5.5))
        names, values, colors = [], [], []
        palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        for i, v in enumerate(parallel):
            for w in sorted(data[v]):
                if n in data[v][w]:
                    names.append(f"{LABELS[v]}\n{w} {WORKER_NAME.get(v, '')}")
                    values.append(tseq[n] / data[v][w][n])
                    colors.append(palette[i % len(palette)])
        bars = ax.bar(range(len(values)), values, color=colors)
        ax.bar_label(bars, fmt="%.2fx", fontsize=8)
        ax.set_xticks(range(len(values)), names, rotation=60, ha="right", fontsize=8)
        finish(ax, f"Speedup on the largest dataset ({label}, {mb(n):.0f} MB)", "", "Speedup (x)",
               "graphs/4_speedup_largest_size.png", logx=False)

    # 5. Summary table printed for the report
    print("\nSummary (best setting per version):")
    print(f"{'dataset':>16} {'n':>6} {'MB':>9} {'seq (s)':>10} " + " ".join(f"{v:>14}" for v in parallel))
    for n in sorted(tseq)[:: max(1, len(tseq) // 12)] + [max(tseq)]:
        cells = []
        for v in parallel:
            best = best_config(data[v])
            cells.append(f"{tseq[n] / best[n][0]:13.2f}x" if n in best else f"{'-':>14}")
        print(f"{n[1]:>16} {n[0]:6d} {mb(n):9.3f} {tseq[n]:10.4f} " + " ".join(cells))


if __name__ == "__main__":
    main()
