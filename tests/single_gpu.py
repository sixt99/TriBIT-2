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
    # The degree-ranked clique occupies the last IDs, ending 32 vertices
    # past a 256-bit boundary. Disperse its original IDs to exercise the
    # ranked path. Each additional vertex closes exactly one triangle.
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
    # More vertices than entries disables the resident input copy.
    # The tiled kernel still needs its index after early deduplication.
    check("nonresident rectangles", 8193, tiled + tiled[::5])
    # Cross 128- and 256-bit strip boundaries, including a partial final
    # strip. Sorted edges favor four words. Shuffling breaks adjacency
    # locality while preserving the graph and its eight-word intersections.
    pack_rng = random.Random(127)
    packed = [(i, k) for i in range(1, 530) for k in range(i + 1, 530)
              if pack_rng.random() < (0.50 if i <= 192 else 0.08)]
    check("packed strips, ordered", 529, packed)
    pack_rng.shuffle(packed)
    check("packed strips, shuffled", 529, packed + [(b, a) for a, b in packed[::11]])
    # Only the upper half of a 32-row A tile is occupied. Exercise bit
    # 31, holes in B, and a final partial group of eight destinations.
    mid = [v for v in range(273, 289) if v != 283]
    dst = [k for k in range(769, 1026) if k % 5 != 2]
    high_half = [(i, k) for i in range(1, 129) for k in mid + dst]
    high_half += [(v, k) for v in mid for k in dst if (v ^ k) & 1]
    check("packed upper half", 1025, high_half)
    # High local reuse without enough density to allocate the whole triangle.
    # Include holes, a partial strip, both B halves and reversed duplicates.
    sparse = [(i, k) for i in range(1, 257)
              for k in [*range(i + 1, 385), *range(8161, 8194)]
              if (i * 3 + k) % 7]
    check("sparse packed strips", 8193, sparse + [(k, i) for i, k in sparse[::13]])
    check("hashed packed strips", 65536, sparse + [(k, i) for i, k in sparse[::13]])
    # Each source/destination pair of strips occupies one 128 x 16 tile
    # with 20 edges. This fits the exact bitmap budget (16 per tile),
    # but would exceed the earlier conservative hash capacity.
    budget = [(i, k) for group in range(1, 8193, 128) for i in (group, group + 1)
              for base in range(8193, 12289, 128) for k in range(base, base + 10)]
    check("bitmap tile budget", 16384, budget + [(8193, 8194), (8194, 8193)])
    # Local runs of eight adjacent neighbors trigger sparse packing but
    # require more tiles than its bounded table. Fallback must count each
    # triangle once despite partially successful insertions.
    overflow = [(i, k) for i in range(1, 4097, 128)
                for base in range(4097, 8193, 16) for k in range(base, base + 8)]
    check("sparse strip overflow", 16384, overflow + [(4097, 4098)])
    check("hash probe overflow", 65536, overflow + [(4097, 4098)])
    # More than 32K unique edges, with empty source groups and a partial
    # group. The segmented sort must preserve destination order within a row.
    clique = list(combinations([*range(1, 134), *range(514, 649)], 2))
    rng.shuffle(clique)
    check("segmented source sort", 1024, clique + clique[::7])
    # A regular graph with sorted upper rows. Leave gaps and use a partial
    # last group. One late inversion or repeat must disable the fast path.
    ordered = [(i, j) for i in range(1, 8194) if (i - 1) // 32 != 15
               for j in range(i + 1, min(i + 9, 8194))]
    check("sorted upper rows", 8193, ordered)
    check("late inversion", 8193, ordered[:-2] + ordered[-2:][::-1])
    check("adjacent duplicate", 8193, ordered + [ordered[-1]])
    # The 32nd source and largest destination make an all-ones local key.
    # Equal-valued padding must not corrupt the high column bits.
    maximum = [(i, j) for i in range(1, 8193) for j in range(i + 1, min(i + 7, 8193))]
    check("maximum local key", 8192, sorted(maximum + [(31, 8192), (32, 8192)]))
    # The first column groups have 32 * 32 edges. A single extra edge
    # exceeds one block's capacity and requires the general sort.
    full = [(i, j) for i in range(1, 2049) for j in range(i + 1, min(i + 33, 2049))]
    check("full sorted group", 2048, full)
    check("oversized sorted group", 2048, sorted(full + [(1, 34)]))
    # Pad the input with duplicates to retain the original vertex order and
    # engage the bitmap index. Cluster rows with colliding bits in sparse
    # buckets, including misses and hits more than 16 rows from a bucket end.
    cluster = [(1, 33)] + [(1, b) for b in range(3601, 3681)]
    cluster += [(33, b) for b in range(3601, 3681) if b % 3]
    check("sparse bucket collisions", 3904, cluster + [(1, 33)] * (3904 - len(cluster)))
    for n in (31, 32, 33, 65, 256, 1025):
        edges = [(rng.randint(1, n), rng.randint(1, n)) for _ in range(12 * n)]
        check(f"random {n}", n, edges)
    # A skewed graph with long gaps exercises per-vertex ranking, the
    # lower-column index, and duplicate edges in both orientations.
    hubs = [(a, b) for a in range(1, 21) for b in range(1025, 2049)]
    rng.shuffle(hubs)
    check("skewed", 2048, hubs + [(b, a) for a, b in hubs[::3]] + [(1, 2), (1025, 1026)])
    # High endpoint skew and a long run of adjacent edges. The star
    # leaves disappear, while two triangles survive. Reversals can keep
    # a leaf in the filtered input but must not add triangles.
    star = [(1, i) for i in range(2, 65537)]
    check("leaf pruning", 65536, star + [(2, 3), (4, 5), (3, 2), (6, 1)])
    check("star with duplicate", 65536, star + [(65536, 1)])
    # Surviving endpoints cross word boundaries, including the final bit
    # of the last word. Shuffling separates repeated occurrences across
    # warps and mixes first and second endpoint updates to the same word.
    survivors = [2, 31, 32, 33, 63, 64, 65, 1024, 1025, 65535, 65536]
    core = list(combinations(survivors, 2))
    shuffled = star + core + [(b, a) for a, b in core[::3]]
    random.Random(72).shuffle(shuffled)
    check("leaf bitmap rank", 65536, shuffled)
    # A star plus a matching leaves many IDs after compaction and forces
    # the next degree pass to process a partially filled final word.
    check("leaf bitmap matching", 65536, star + [(i, i + 1) for i in range(2, 32001, 2)])
    # Enough nonlocal, degree-ranked upper masks to sort work by column.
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
    # Exercise multiple MMA iterations, partially filled warps, and both
    # sparse and directly indexed masks after vertex reordering.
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
    # Cross the duplicate detector's first grid stride. One internal edge
    # closes a triangle with every vertex in the other partition.
    bipartite = [(i, j) for i in range(1, 1025) for j in range(1025, 2049)]
    bipartite.append((1023, 1024))
    check("large unique input", 2048, bipartite)
    # A late duplicate must also leave offsets for subsequent rows intact.
    bipartite.extend([(2048, 1024), (2046, 2047), (2046, 2048), (2047, 2048)])
    check("late reversed duplicate", 2048, bipartite)
    # No remaining row tasks in the clique-only case. With leaves, both
    # kernels must contribute, including across all hub width boundaries.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "hubs.mtx"
        for leaves in (0, 40000):
            expected = write_hub_graph(path, leaves)
            check_file(f"hub bands with {leaves} leaves", path, expected)
        # Add enough residual tasks to group by column. The last 32 IDs
        # need a 17th column bit that the grouping key can omit.
        expected = write_hub_graph(path, 114688, n=2**21 + 32)
        check_file("wide hub column IDs", path, expected)
    check("invalid dimension", high + 1, [], error="padded")
    check("invalid ID", 4, [(1, 5)], error="invalid vertex")
