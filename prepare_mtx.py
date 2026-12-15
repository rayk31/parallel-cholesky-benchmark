"""
prepare_mtx.py - get the SuiteSparse matrices ready for the benchmark

Usage:  python prepare_mtx.py --repo <github_user>/<repo> [--path datasets] [--folder datasets]
  0. Downloads every dataset file (.tar.gz / .mtx) from the GitHub repository
     into the local folder (files already downloaded are skipped).
  1. Unpacks every .tar.gz (Matrix Market download) and keeps the main .mtx file.
  2. Reads each file's size n and skips any that is not square, not real, or n > 8000.
  3. Runs Cholesky_Seq.exe on each one to check it works and to get the
     expected checksum (every other version must match it).
  4. Writes datasets_mtx.csv, sorted by n.
"""
import argparse
import csv
import json
import os
import urllib.request
import re
import subprocess
import sys
import tarfile

MAX_N = 10000


def download(repo, path, folder, branch):
    """Download all dataset files listed in the GitHub repo folder."""
    os.makedirs(folder, exist_ok=True)
    items = None
    for p in (path, ""):                     # the given folder, else the repository root
        for b in (branch, "main", "master"):
            url = f"https://api.github.com/repos/{repo}/contents/{p}?ref={b}"
            try:
                with urllib.request.urlopen(url) as r:
                    items = json.load(r)
                break
            except Exception:
                continue
        if items is not None and any(it["name"].endswith((".tar.gz", ".mtx")) for it in items):
            path = p
            break
    if items is None:
        raise RuntimeError(f"cannot read github.com/{repo}")
    files = [it for it in items if it["type"] == "file"
             and (it["name"].endswith(".tar.gz") or it["name"].endswith(".mtx"))]
    print(f"{len(files)} dataset files in github.com/{repo}/{path}")
    for k, it in enumerate(files, 1):
        target = os.path.join(folder, it["name"])
        if os.path.exists(target) and os.path.getsize(target) == it["size"]:
            continue
        print(f"  [{k}/{len(files)}] downloading {it['name']}")
        urllib.request.urlretrieve(it["download_url"], target)


def unpack(folder):
    for name in os.listdir(folder):
        if not name.endswith(".tar.gz"):
            continue
        base = name[:-len(".tar.gz")]
        target = os.path.join(folder, base + ".mtx")
        if os.path.exists(target):
            continue
        with tarfile.open(os.path.join(folder, name)) as t:
            member = next((m for m in t.getmembers()
                           if os.path.basename(m.name) == base + ".mtx"), None)
            if member is None:
                print("  no", base + ".mtx", "inside", name)
                continue
            src = t.extractfile(member)
            with open(target, "wb") as out:
                out.write(src.read())
        print("  unpacked", base + ".mtx")


def header(path):
    with open(path) as f:
        first = f.readline().lower()
        line = f.readline()
        while line.startswith("%"):
            line = f.readline()
    parts = line.split()
    rows, cols = int(parts[0]), int(parts[1])
    ok = "real" in first or "integer" in first
    return rows, cols, ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", help="GitHub repository, e.g. raykhoo/cholesky-datasets")
    p.add_argument("--path", default="datasets", help="folder inside the repository")
    p.add_argument("--branch", default="main")
    p.add_argument("--folder", default="datasets", help="local download folder")
    args = p.parse_args()
    folder = os.path.abspath(args.folder)
    if args.repo:
        print("Downloading datasets from GitHub...")
        try:
            download(args.repo, args.path, folder, args.branch)
        except Exception as e:
            print(f"  Could not download from GitHub ({e}); using the files already in {folder}")
    seq_exe = os.path.abspath("Cholesky_Seq.exe" if os.name == "nt" else "./Cholesky_Seq")
    print("Unpacking...")
    unpack(folder)

    rows_out = []
    files = sorted(f for f in os.listdir(folder) if f.endswith(".mtx"))
    print(f"\nChecking {len(files)} .mtx files with the sequential program...")
    for f in files:
        path = os.path.join(folder, f)
        rows, cols, ok = header(path)
        if not ok or rows != cols or rows > MAX_N:
            print(f"  skip {f} ({rows} x {cols}{'' if ok else ', not real'})")
            continue
        out = subprocess.run([seq_exe, path], capture_output=True, text=True, timeout=3600)
        m = re.search(r"^RESULT,seq,(\d+),1,([^,]+),([^,]+),", out.stdout, re.M)
        if not m:
            print(f"  skip {f}: sequential program failed ({out.stdout.strip()[-60:]})")
            continue
        n = int(m.group(1))
        rows_out.append({"name": f[:-4], "file": path, "n": n, "matrix_bytes": n * n * 8,
                         "size": f"{n * n * 8 / 2**20:.3f} MB", "expected_checksum": m.group(3)})
        print(f"  ok   {f:30s} n = {n}")

    rows_out.sort(key=lambda r: (r["n"], r["name"]))
    with open("datasets_mtx.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset_id", "name", "file", "n", "matrix_bytes",
                                           "size", "expected_checksum"])
        w.writeheader()
        for i, r in enumerate(rows_out, 1):
            w.writerow({"dataset_id": i, **r})
    print(f"\n{len(rows_out)} datasets written to datasets_mtx.csv "
          f"(n = {rows_out[0]['n']} to {rows_out[-1]['n']})" if rows_out else "\nNo usable datasets.")


if __name__ == "__main__":
    main()
