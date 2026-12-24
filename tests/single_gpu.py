"""Run after make single on a CUDA node. Optionally pass the executable path."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile


def triangles(edges):
    forward = defaultdict(set)
    for a, b in edges:
        if a != b:
            forward[min(a, b)].add(max(a, b))
    return sum(len(ids.intersection(forward.get(b, ()))) for ids in forward.values() for b in ids)


def check(name, n, edges, repeats=1, error=None):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "graph.mtx"
        with path.open("w") as stream:
            stream.write("%%MatrixMarket matrix coordinate real general\n% Test graph\n")
            stream.write(f"{n} {n} {len(edges) * repeats}\n")
            records = "\r\n".join(f"{a}\t{b} 1.0" for a, b in edges)
            # Exercise chunk boundaries and a final line without a newline.
            for i in range(repeats):
                if i:
                    stream.write("\r\n")
                stream.write(records)
        executable = sys.argv[1] if len(sys.argv) > 1 else "./tribit"
        run = subprocess.run([executable, "-i", str(path)], text=True, capture_output=True, timeout=90)
        if error:
            ok = run.returncode != 0 and error in run.stderr
        else:
            match = re.search(r"Triangles\s*:\s*(\d+)", run.stdout)
            ok = (run.returncode == 0 and match and int(match[1]) == triangles(edges)
                  and "Cuda error at" not in run.stdout)
        if not ok:
            raise AssertionError(f"{name}\n{run.stdout}\n{run.stderr}")
        print(f"PASS {name}", flush=True)


if __name__ == "__main__":
    rng = random.Random(42)
    check("empty", 1, [])
    check("singleton", 2, [(1, 2)])
    check("empty column groups", 130, [(1, 2), (1, 66), (1, 129), (2, 66)])
    check("dense", 133, list(combinations(range(1, 134), 2)))
    for n in (31, 32, 33, 65, 256, 1025):
        edges = [(rng.randint(1, n), rng.randint(1, n)) for _ in range(12 * n)]
        check(f"random {n}", n, edges)
    high = 2**32 - 32
    check("high IDs", high, list(combinations([1, 2**31 + 1, high - 32, high], 2)))
    check("parallel input", 128, list(combinations(range(1, 65), 2)), repeats=600)
    check("invalid dimension", high + 1, [], error="padded")
    check("invalid ID", 4, [(1, 5)], error="invalid vertex")
