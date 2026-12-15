"""
run_benchmark.py - run one version (seq / OpenMP / MPI / CUDA) on every SuiteSparse dataset

Examples (Windows):
    python run_benchmark.py --version omp  --cmd "Cholesky_OMP.exe {file} {workers}" --workers 1 2 4 8
    python run_benchmark.py --version mpi  --cmd "mpiexec -n {workers} Cholesky_MPI.exe {file}" --workers 1 2 4 8
    python run_benchmark.py --version cuda --cmd "cholesky_cuda.exe {file}"

{file} = path of the .mtx file, {n} = its size, {workers} = threads / processes.
The program prints  RESULT,<version>,<n>,<workers>,<time_s>,<checksum>,1
Each checksum is compared with the sequential one in datasets_mtx.csv.
Results go to results_<version>.csv. Then run:  python plot_results.py
"""
import argparse
import csv
import shlex
import statistics
import subprocess
import time


def run(cmd, timeout):
    out = subprocess.run(shlex.split(cmd, posix=False), capture_output=True, text=True, timeout=timeout)
    rows = []
    for line in out.stdout.splitlines():
        if line.startswith("RESULT,"):
            _, version, n, workers, t, chk, ok = line.strip().split(",")
            rows.append({"version": version, "n": int(n), "workers": int(workers),
                         "time_s": float(t), "checksum": float(chk), "correct": int(ok)})
    if not rows:
        print(out.stdout[-500:], out.stderr[-500:])
        raise RuntimeError(f"No RESULT line printed by: {cmd}")
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--version", required=True)
    p.add_argument("--cmd", required=True)
    p.add_argument("--workers", type=int, nargs="*", default=[1])
    p.add_argument("--datasets", default="datasets_mtx.csv")
    p.add_argument("--timeout", type=int, default=3600)
    args = p.parse_args()

    with open(args.datasets, newline="") as f:
        datasets = list(csv.DictReader(f))
    out_name = f"results_{args.version}.csv"
    print(f"{len(datasets)} datasets, workers {args.workers} -> {out_name}\n")

    fields = ["version", "dataset", "n", "bytes", "workers", "time_s", "checksum", "correct", "runs"]
    started = time.time()
    with open(out_name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, d in enumerate(datasets, 1):
            n, expected = int(d["n"]), float(d["expected_checksum"])
            repeats = 3 if n <= 1000 else 1          # small sizes are noisy -> median of 3
            for w in args.workers:
                cmd = args.cmd.format(file=d["file"], n=n, workers=w)
                collected = {}
                for _ in range(repeats):
                    for r in run(cmd, args.timeout):
                        collected.setdefault((r["version"], r["workers"]), []).append(r)
                for (version, workers), rows in sorted(collected.items()):
                    chk = rows[0]["checksum"]
                    ok = abs(chk - expected) <= 1e-6 * max(abs(expected), 1.0)
                    writer.writerow({"version": version, "dataset": d["name"], "n": n,
                                     "bytes": n * n * 8, "workers": workers,
                                     "time_s": statistics.median(r["time_s"] for r in rows),
                                     "checksum": f"{chk:.10e}", "correct": int(ok),
                                     "runs": len(rows)})
                    if not ok:
                        print(f"   CHECK {d['name']} ({version}, {workers}): checksum {chk:.10e}, "
                              f"expected {expected:.10e}")
            f.flush()
            print(f"[{i:3d}/{len(datasets)}] {d['name']:20s} n = {n:6d} ({d['size']:>12})  "
                  f"elapsed {(time.time() - started) / 60:5.1f} min")
    print(f"\nSaved {out_name}")


if __name__ == "__main__":
    main()
