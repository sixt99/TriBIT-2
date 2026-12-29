"""Run after make single on a CUDA node. Optionally pass the executable path."""

from collections import defaultdict
from itertools import combinations
from math import comb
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
        check_file(name, path, None if error else triangles(edges), error)


def check_file(name, path, expected, error=None):
    executable = sys.argv[1] if len(sys.argv) > 1 else "./tribit"
    run = subprocess.run([executable, "-i", str(path)], text=True, capture_output=True, timeout=90)
    if error:
        ok = run.returncode != 0 and error in run.stderr
    else:
        match = re.search(r"Triangles\s*:\s*(\d+)", run.stdout)
        ok = (run.returncode == 0 and match and int(match[1]) == expected
              and "Cuda error at" not in run.stdout)
    if not ok:
        raise AssertionError(f"{name}\n{run.stdout}\n{run.stderr}")
    print(f"PASS {name}", flush=True)


def write_hub_graph(path, leaves, n=2**17 + 32):
    # Scatter the clique across many source slices. Each leaf closes one triangle.
    core = [1 + (i % 512) * 256 + i // 512 for i in range(4097)]
    with path.open("w") as stream:
        stream.write("%%MatrixMarket matrix coordinate pattern general\n")
        stream.write(f"{n} {n} {comb(len(core), 2) + 2 * leaves}\n")
        for i, u in enumerate(core):
            stream.writelines(f"{u} {v}\n" for v in core[i + 1:])
        for i in range(leaves):
            leaf = 32 + (i % 512) * 256 + i // 512
            stream.write(f"{leaf} {core[i % 4095]}\n{leaf} {core[-1 - i % 2]}\n")
    return comb(len(core), 3) + leaves


if __name__ == "__main__":
    rng = random.Random(42)
    check("empty", 1, [])
    check("loops only", 33, [(1, 1), (33, 33)])
    # Rows 65 and 80 share two earlier neighbors with 100. Only 65
    # closes a triangle with 100. Row 81 is in the next aligned tile.
    shared = [(i, v) for i in (1, 32) for v in (65, 80, 81, 100)]
    check("empty gate", 100, shared)
    check("partial gate", 100, shared + [(65, 100), (100, 65)])
    check("both gate halves", 100, shared + [(65, 100), (81, 100)])
    # Several 16-bit source masks, gate bits in both halves of a 16-ID group,
    # and a partially populated final slice. Repeat edges in reverse.
    sources = [1, 32, 33, 64, 65, 96, 97, 128]
    rows = [129, 144, 161, 176, 193, 208, 225, 240, 256, 257, 259]
    wide = [(a, b) for a in sources for b in rows if (a + b) % 3]
    wide += list(combinations(rows, 2))
    check("16-bit masks and gates", 259, wide + [(b, a) for a, b in wide[::3]])
    # The same k closes triangles at both ends of a gate. Vary list lengths to
    # exercise scanning either the gate or the candidate list.
    for extra in (0, 100):
        pairs = [(1, v) for v in [17, 24, 25, 32, 33] + list(range(34, 34 + extra))]
        pairs += [(v, 33) for v in (17, 24, 25, 32)]
        check(f"single 16-bit gate {extra}", 135, pairs + [(33, 25)])
    boundary = [1, 16, 17, 32, 33, 48, 49, 64, 65, 80, 81]
    check("16-bit slice boundaries", 81, list(combinations(boundary, 2)) + [(81, 16)])
    check("singleton", 2, [(1, 2)])
    check("empty column groups", 130, [(1, 2), (1, 66), (1, 129), (2, 66)])
    check("dense", 133, list(combinations(range(1, 134), 2)))
    # One shared source slice, holes in both halves of a middle slice,
    # and partial overlap among the closing edges. Include a short column
    # and a long one to exercise both directions of the tiled traversal.
    middle = [v for v in range(33, 65) if v not in (34, 41, 52, 63)]
    last = list(range(97, 168))
    tiled = [(i, v) for i in range(1, 33) for v in middle + last
             if (i + v) % 5]
    tiled += [(v, k) for v in middle for k in last[:27] if (v + k) % 3]
    tiled += [(v, k) for v in middle for k in middle if v < k and (v ^ k) & 1]
    check("masked rectangles", 171, tiled + [(b, a) for a, b in tiled[::9]])
    # The same rectangles must work when the input is packed in place.
    check("nonresident rectangles", 8193, tiled + tiled[::5])
    # Cross slice boundaries, shuffle input and reverse duplicate edges.
    pack_rng = random.Random(127)
    packed = [(i, k) for i in range(1, 530) for k in range(i + 1, 530)
              if pack_rng.random() < (0.50 if i <= 192 else 0.08)]
    check("multi-slice, ordered", 529, packed)
    pack_rng.shuffle(packed)
    check("multi-slice, shuffled", 529, packed + [(b, a) for a, b in packed[::11]])
    # Dense clique with low adjacent reuse. Hit both sides of the
    # 256-source boundary and leave a partially populated final strip.
    wide = list(combinations(range(1, 514), 2))
    pack_rng.shuffle(wide)
    check("wide dense strips", 768, wide)
    # Only the last 16 IDs of a gate word are active. Include holes and a short final B group.
    mid = [v for v in range(273, 289) if v != 283]
    dst = [k for k in range(769, 1026) if k % 5 != 2]
    high_half = [(i, k) for i in range(1, 129) for k in mid + dst]
    high_half += [(v, k) for v in mid for k in dst if (v ^ k) & 1]
    check("gate second half", 1025, high_half)
    # Exercise distant destination IDs and reversed duplicates.
    sparse = [(i, k) for i in range(1, 257)
              for k in [*range(i + 1, 385), *range(8161, 8194)]
              if (i * 3 + k) % 7]
    check("distant rows", 8193, sparse + [(k, i) for i, k in sparse[::13]])
    check("distant rows with padding", 65536, sparse + [(k, i) for i, k in sparse[::13]])
    # Multiple source slices share many destination groups.
    budget = [(i, k) for group in range(1, 8193, 128) for i in (group, group + 1)
              for base in range(8193, 12289, 128) for k in range(base, base + 10)]
    check("shared candidate groups", 16384, budget + [(8193, 8194), (8194, 8193)])
    # Eight candidates per group with very few closing edges.
    overflow = [(i, k) for i in range(1, 4097, 128)
                for base in range(4097, 8193, 16) for k in range(base, base + 8)]
    check("sparse gates", 16384, overflow + [(4097, 4098)])
    check("sparse gates with padding", 65536, overflow + [(4097, 4098)])
    # Shuffled clique with empty source groups and a partial final group.
    clique = list(combinations([*range(1, 134), *range(514, 649)], 2))
    rng.shuffle(clique)
    check("shuffled clique", 1024, clique + clique[::7])
    # Input order and duplicate edges must not affect the compressed masks.
    ordered = [(i, j) for i in range(1, 8194) if (i - 1) // 32 != 15
               for j in range(i + 1, min(i + 9, 8194))]
    check("sorted upper rows", 8193, ordered)
    check("late inversion", 8193, ordered[:-2] + ordered[-2:][::-1])
    check("adjacent duplicate", 8193, ordered + [ordered[-1]])
    # The 32nd source and largest destination make an all-ones local key.
    maximum = [(i, j) for i in range(1, 8193) for j in range(i + 1, min(i + 7, 8193))]
    check("maximum local key", 8192, sorted(maximum + [(31, 8192), (32, 8192)]))
    # Exercise a full 32-by-32 group and an extra destination.
    full = [(i, j) for i in range(1, 2049) for j in range(i + 1, min(i + 33, 2049))]
    check("full sorted group", 2048, full)
    check("oversized sorted group", 2048, sorted(full + [(1, 34)]))
    # Exercise colliding bits in sparse index buckets and long searches.
    cluster = [(1, 33)] + [(1, b) for b in range(3601, 3681)]
    cluster += [(33, b) for b in range(3601, 3681) if b % 3]
    check("sparse bucket collisions", 3904, cluster + [(1, 33)] * (3904 - len(cluster)))
    for n in (31, 32, 33, 65, 256, 1025):
        edges = [(rng.randint(1, n), rng.randint(1, n)) for _ in range(12 * n)]
        check(f"random {n}", n, edges)
    # Skewed input with gaps and duplicate edges in both orientations.
    hubs = [(a, b) for a in range(1, 21) for b in range(1025, 2049)]
    rng.shuffle(hubs)
    check("skewed", 2048, hubs + [(b, a) for a, b in hubs[::3]] + [(1, 2), (1025, 1026)])
    # Only two triangles survive after duplicate removal.
    star = [(1, i) for i in range(2, 65537)]
    check("star plus two triangles", 65536, star + [(2, 3), (4, 5), (3, 2), (6, 1)])
    check("star with duplicate", 65536, star + [(65536, 1)])
    # Shuffle endpoints around word boundaries, including the last bit.
    survivors = [2, 31, 32, 33, 63, 64, 65, 1024, 1025, 65535, 65536]
    core = list(combinations(survivors, 2))
    shuffled = star + core + [(b, a) for a, b in core[::3]]
    random.Random(72).shuffle(shuffled)
    check("star with clique", 65536, shuffled)
    check("star with matching", 65536, star + [(i, i + 1) for i in range(2, 32001, 2)])
    # Many distant candidate vertices with few closing edges.
    grouped = [(v, h) for v in range(8193, 50001) for h in rng.sample(range(1, 4097), 3)]
    grouped += [(a, a + 1) for a in range(1, 4096)]
    rng.shuffle(grouped)
    check("column grouping", 50000, grouped)
    # Keep nearby IDs in 32-vertex groups, including the last partial group.
    local = list(combinations(range(1, 210), 2))
    local += [(a, b) for a in range(1, 65) for b in (16385, 16417, 20001)]
    check("local groups", 20001, local)
    # Large gap between the last useful candidate and the end of row 1.
    check("short column", 513, [(1, b) for b in range(2, 514)] + [(2, 33), (2, 34)])
    # Multiple MMA iterations and partially filled warps.
    mixed = list(combinations(range(1, 150), 2))
    mixed += [(a, b) for a in range(1, 150, 7) for b in range(150, 1024, 19)]
    rng.shuffle(mixed)
    check("mixed mask lookups", 1024, mixed + [(b, a) for a, b in mixed[::5]])
    # Repeated keys and destination IDs crossing the packed sort bit widths.
    for bits in (5, 8, 16, 24, 31):
        ids = [1, 2, 31, 32, 2**bits - 1, 2**bits, 2**bits + 1]
        edges = list(combinations(sorted(set(ids)), 2))
        rng.shuffle(edges)
        check(f"packed {bits + 1} bits", 2**bits + 1, edges + edges[:5])
    high = 2**32 - 32
    check("high IDs", high, list(combinations([1, 2**31 + 1, high - 32, high], 2)))
    check("parallel input", 128, list(combinations(range(1, 65), 2)), repeats=600)
    # One internal edge closes a triangle with every vertex in the other partition.
    bipartite = [(i, j) for i in range(1, 1025) for j in range(1025, 2049)]
    bipartite.append((1023, 1024))
    check("large unique input", 2048, bipartite)
    # A late duplicate must also leave offsets for subsequent rows intact.
    bipartite.extend([(2048, 1024), (2046, 2047), (2046, 2048), (2047, 2048)])
    check("late reversed duplicate", 2048, bipartite)
    # Large counts must fit in the 64-bit reduction.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "hubs.mtx"
        for leaves in (0, 40000):
            expected = write_hub_graph(path, leaves)
            check_file(f"dispersed clique with {leaves} leaves", path, expected)
        expected = write_hub_graph(path, 114688, n=2**21 + 32)
        check_file("wide hub column IDs", path, expected)
    check("invalid dimension", high + 1, [], error="padded")
    check("invalid ID", 4, [(1, 5)], error="invalid vertex")
