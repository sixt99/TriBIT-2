"""Compare a git revision with the working tree on one GPU. Run from the repo root."""

import argparse
import csv
from pathlib import Path
import re
from statistics import median
import subprocess
import sys


SOURCE = Path("src/single_gpu/tribit.cu")
TRIALS = 5
FIELDS = ("status", "triangles", "pre_ms", "kernel_ms", "total_ms", "peak_bytes")


def build(source, name, directory, revision=None):
    # Keep one warmup, time the same five runs without reloading the graph,
    # then query peak pool usage outside the measured interval.
    call = "  count_triangles(chunks, config, resident, true);"
    if call not in source:
        call = "  count_triangles(chunks, nnz, config, resident, true);"
    stop = "  cudaProfilerStop();"
    if source.count(call) != 1 or source.count(stop) != 1:
        raise ValueError(f"{name} has a different benchmark driver")
    source = source.replace(call, f"  for (int i = 0; i < {TRIALS}; ++i)\n  {call}")
    source = source.replace(stop, stop + """
  cudaMemPool_t pool;
  uint64_t peak = 0;
  if (cudaDeviceGetDefaultMemPool(&pool, 0) != cudaSuccess ||
      cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &peak) != cudaSuccess) return 3;
  std::cerr << "peak " << peak << std::endl;""")
    binary = directory / name
    # Resolve relative includes against the same revision as the driver.
    root = directory / f"{name}-source"
    cu = root / SOURCE
    cu.parent.mkdir(parents=True)
    if '#include "../common/' in source:
        common = Path("src/common")
        (root / common).mkdir()
        if revision:
            files = subprocess.check_output(
                ["git", "ls-tree", "-r", "--name-only", revision, "--", common], text=True)
            for path in files.splitlines():
                (root / path).write_bytes(subprocess.check_output(["git", "show", f"{revision}:{path}"]))
        else:
            for path in common.glob("*.cuh"):
                (root / path).write_bytes(path.read_bytes())
    cu.write_text(source)
    subprocess.run(["make", "-B", "single", f"SINGLE_SOURCE={cu}", f"SINGLE_TARGET={binary}"],
                   check=True)
    return binary


def measure(binary, matrix, directory):
    log = directory / f"{matrix.stem}-{binary.name}.log"
    try:
        with log.open("wb") as stream:
            proc = subprocess.run([binary, "-i", matrix], stdout=stream, stderr=subprocess.STDOUT,
                                  timeout=160)
    except subprocess.TimeoutExpired:
        return ("timeout",) + ("",) * 5
    if proc.returncode:
        return (f"exit_{proc.returncode}",) + ("",) * 5
    text = log.read_text(errors="replace")
    p = list(map(float, re.findall(r"Preprocessing \(ms\)\s*:\s*([0-9.]+)", text)))
    k = list(map(float, re.findall(r"Kernel \(ms\)\s*:\s*([0-9.]+)", text)))
    counts = re.findall(r"Triangles\s*:\s*(\d+)", text)
    peaks = re.findall(r"^peak (\d+)$", text, re.MULTILINE)
    if any(len(v) != TRIALS for v in (p, k, counts)) or len(peaks) != 1 or "Cuda error at" in text:
        return ("invalid",) + ("",) * 5
    if len(set(counts)) != 1:
        return ("unstable",) + ("",) * 5
    total = median(x + y for x, y in zip(p, k))
    return "ok", counts[0], median(p), median(k), round(total, 3), int(peaks[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", help="git revision with the same single-GPU driver")
    parser.add_argument("output", type=Path, help="new directory for binaries, raw logs and CSV")
    parser.add_argument("graphs", nargs="*", help="matrix names, defaults to all primary matrices")
    parser.add_argument("--data", type=Path, default=Path("artifact/data"))
    args = parser.parse_args()
    paths = ([args.data / g / f"{g}.mtx" for g in args.graphs] if args.graphs else
             [p for p in args.data.glob("*/*.mtx") if p.stem == p.parent.name])
    if not paths:
        parser.error(f"no matrices in {args.data}")
    paths.sort(key=lambda p: (p.stat().st_size, p.stem))
    out = args.output.resolve()
    out.mkdir(parents=True)
    baseline = subprocess.check_output(["git", "show", f"{args.baseline}:{SOURCE}"], text=True)
    before = build(baseline, "before", out, args.baseline)
    after = build(SOURCE.read_text(), "after", out)
    failed = False
    with (out / "comparison.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["graph", "status", "speedup"] +
                        [f"{v}_{field}" for v in ("old", "new") for field in FIELDS])
        for i, graph in enumerate(paths):
            order = (before, after) if i % 2 == 0 else (after, before)
            runs = {binary: measure(binary, graph, out) for binary in order}
            a, b = runs[before], runs[after]
            ok = a[0] == b[0] == "ok"
            status = ("match" if a[1] == b[1] else "mismatch") if ok else "error"
            failed |= status != "match"
            speedup = round(a[4] / b[4], 3) if status == "match" and b[4] else ""
            writer.writerow([graph.stem, status, speedup, *a, *b])
            stream.flush()
            print(f"{i + 1}/{len(paths)}", graph.stem, status, a[0], b[0], speedup, flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
