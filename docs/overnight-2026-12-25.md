# TriBIT-2 single-GPU experiments, 25 December 2026

## Findings

The most substantial change on very sparse inputs was removing work around leaves. The three MAWI matrices went from seconds to tens of milliseconds. On Kron the speedup came from a dense upper-triangle pass for the hubs and a separate sparse residual traversal. Batching also made three graphs fit on one H100 where the previous binary failed. Performance depends on graph structure. Across the first collection sweep the median speedup on graphs completed by both binaries was only 1.003×.

The final source is commit `e53c802`. The table reports milliseconds. Totals include preprocessing and counting. The [paired measurements](overnight-rechecks.csv) and [large-graph runs](overnight-large.csv) contain the values behind this table. Twitter7 compares the original binary's first collection measurement with a later final build run. The same baseline binary and hardware were used.

| Graph | Old total | New prep | New count | New total | Speedup | Triangles | Series |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| mawi_201512020030 | 2,658.765 | 9.872 | 0.170 | 10.041 | 264.791× | 6 | quiet |
| mawi_201512020130 | 4,010.734 | 18.488 | 0.371 | 18.859 | 212.669× | 10 | quiet |
| mawi_201512020330 | 8,583.516 | 32.211 | 0.983 | 33.194 | 258.586× | 26 | quiet |
| twitter7 | 14,955.443 | 507.744 | 528.987 | 1,036.688 | 14.426× | 34,824,916,864 | bigcheck |
| kron_g500-logn21 | 64.654 | 21.012 | 24.670 | 45.682 | 1.415× | 8,815,649,682 | steady |
| kron_g500-logn20 | 25.876 | 9.969 | 7.804 | 17.767 | 1.456× | 3,803,609,518 | steady |
| kron_g500-logn19 | 9.723 | 4.919 | 2.601 | 7.519 | 1.293× | 1,625,559,121 | steady |
| kron_g500-logn18 | 3.824 | 2.358 | 0.880 | 3.241 | 1.180× | 687,677,667 | steady |
| mycielskian20 | 1,270.190 | 240.911 | 471.228 | 712.279 | 1.783× | 0 | releasecheck |
| com-Orkut | 63.222 | 33.415 | 25.112 | 58.421 | 1.082× | 627,584,181 | steady |
| soc-LiveJournal1 | 23.436 | 17.828 | 4.165 | 21.996 | 1.065× | 285,730,264 | steady |
| com-LiveJournal | 17.921 | 8.978 | 9.231 | 18.213 | 0.984× | 177,820,130 | steady |
| indochina-2004 | 8.009 | 5.309 | 2.580 | 7.889 | 1.015× | 60,115,561,372 | steady |
| coPapersDBLP | 4.573 | 2.040 | 1.617 | 3.656 | 1.251× | 444,095,058 | steady |
| com-Friendster | Out of memory | 836.719 | 713.869 | 1,550.598 | — | 4,173,724,142 | bigcheck |
| GAP-kron | Out of memory | 939.071 | 1,925.381 | 2,865.223 | — | 106,873,365,648 | bigcheck |
| GAP-urand | Out of memory | 1,137.147 | 311.037 | 1,448.266 | — | 5,378 | bigcheck |

Kron-21 counting alone dropped from 41.923 to 24.670 ms. The two stages moved differently on some inputs. The 15-run com-LiveJournal comparison was 1.6 percent slower overall, with almost identical counting time. A further three 15-trial pairs yielded 18.029 ms before and 18.057 ms after across 45 samples each. I kept the original 15-trial observation in the table. The timing differences on other graph families should not be extrapolated to all inputs.

## What was verified

* The [collection sweep](overnight-collection.csv) covered 557 primary Matrix Market files using a development snapshot before the final fixes. All 554 baseline successes matched. The old binary exhausted GPU memory on com-Friendster, GAP-urand and GAP-kron. The development build also ran out of memory partway through repeated GAP-kron runs. The runner returned failure because it records a nonzero exit whenever either binary fails. The later final build completed all three and matched the independent CSR calculation.
* The final code was timed on 37 distinct downloaded matrices, counting overlaps once. The test snapshot and the commit differ only in comment placement. A smoke test with the rebuilt checkout also confirmed 608,389 triangles on Wiki-Vote and 8,815,649,682 on Kron-21. The single-GPU test suite passed all 47 tests, including high IDs, repeated and reversed edges, bitmap and hash fallback, pruning, and the 4,097-vertex clique with and without 40,000 extra vertices. The clique ended 32 bits past a 256-bit boundary. The expected counts were 11,453,245,440 and 11,453,285,440. Both the dense-only and mixed paths were confirmed with dispatch tracing.
* A temporary build forced nonresident traversal with a batch size of 65,537 entries to split runs even on small graphs. All 47 tests passed again. Compute Sanitizer memcheck and synccheck each ran on seven targeted cases on both builds, for 28 clean checks. The seven cases covered two hub graphs, both strip formats, both overflow paths and a star with duplicate and reversed edges.
* The reruns file retains successes and failures. `final2-trials` tested early batching. `smallcheck`, `isolated` and `finalcheck` investigated timing variation and intermediate fixes. `review` compared the first optimized commit with larger batches, with `3d183be` as its baseline. All other pairs use `af6bb8e`. `releasecheck` used the final source and `steady` used 15 trials per executable, without the pool query. `quiet` repeated the long MAWI and web cases. In the table, later focused runs take precedence over earlier timing checks regardless of the direction of change.
* The peak pool usage for GAP-kron was 65,594,706,379 bytes, about 61.1 GiB. Additional GPU users or a smaller device may prevent these runs. The input limit is still 2³¹ − 1 non-loop records. Results apply to the primary files present during this experiment.
* A separate SBATCH repeat, job `50548348`, was submitted for the full collection. The staged source matches `e53c802` by SHA-256. Its output is under `~/tmp/night.Vwpdme/sweep-50548348/` on MareNostrum when it runs. The measurements in this report come from the interactive allocation.

## Scope and method

I compared the working tree with TriBIT-2 commit `af6bb8e` on MareNostrum node `as03r5b19` in allocation `50544251`. Each timed process used one NVIDIA H100 with 65,247 MiB reported by the driver. I loaded CUDA 12.8 and used the repository's C++20, O3 and sm_90 settings. The executable reported Thrust 2.7.0 and CUB 200700. The original paper implementation and multi-GPU code are outside this comparison.

Unless otherwise stated, one warmup preceded five measured runs on the same loaded input. Total is the median of the five sums of preprocessing and kernel time. The two component medians may sum to a slightly different number. Speedup is old median total divided by new median total. Matrix Market parsing, uploads and warmup are excluded. Peak bytes are the CUDA default memory pool's used high-water mark over the process, including warmup. This excludes host memory and device memory outside the pool.

The [prototype measurements](overnight-sweeps.csv) cover 1,080 graph/configuration pairs and 3,540 timed trials. Most parameter sweeps used three repetitions, with seven for the flat bitmap alternatives. They shared a process and some included diagnostic instrumentation. These numbers guided selection. The final paired comparison uses fresh binaries with the same timing wrapper. Differences of a few microseconds on tiny inputs should be interpreted cautiously.

## Profiling and experiments

### Where Kron spends time

Kron-21 had 91,040,932 unique edges and 61,285,223 upper masks. With counters enabled, roughly 9.25 billion of 11.36 billion lookups already used directly addressable masks. The last 8,192 vertex IDs alone accounted for 4.43 billion lookups. Faster searching therefore had limited upside. The largest opportunity was to reuse intersections in that dense corner.

One instrumented preprocessing pass took 2.699 ms for ordering, 5.979 for lower radix sorting, 1.197 for lower reduction, 2.584 for the upper sort, 0.503 for uniqueness, 0.491 for unpacking, 1.124 for indexing, 0.726 for neighbor extraction, 1.192 for upper reduction, 0.358 for its scan, 1.382 for building tasks and 4.709 for grouping. Diagnostic counters greatly increased elapsed time, so that run is excluded from speedups.

### Directory and strip construction

| Prototype | Experiment and decision |
| --- | --- |
| `hier` | Exact two-level occupancy. The top level marks groups of 32 possible tiles. Leaf words mark 16-destination tiles. Prefix sums and two population counts replace hash probes. All six counts matched. On Indochina, the kernel fell from 2.593 to 2.469 ms and peak pool usage fell from 3,249 to 2,210 MiB. Three passes raised preprocessing from 5.432 to 7.502 ms. Rejected for total time. |
| `flat`, `flat2` | Retained the single-level directory where two arrays of 32-bit words fit the memory budget. Initially the limit was two bytes per input entry plus a sentinel. Mark occupied tiles, scan word populations, then fill compact payloads. Tile position equals the exclusive prefix plus the population below the selected bit. Oversized occupancy falls back to compressed masks. |
| `flat2` modes 0–3 | Bit 0 disables strip ranking. Bit 1 uses individual atomic ORs for payload words. Removing ranking raised mip1 from 0.298 to 0.524 ms and gupta2 from 0.165 to 0.257 ms. Mode 2 won on eight of nine graphs. Gupta2 favored aggregation by 0.011 ms. |
| `ins` modes 0–3 | One leader per matching tile walks the hash chain. Bit 0 reads an existing immutable key before trying a compare-and-swap. Bit 1 bypasses aggregation of equal payload words. Kept mode 1 for large directories. Successful probes broadcast the final slot once. A failed insertion invalidates the entire attempt. |

### Dense upper masks on Kron

A vertex order increasing with degree makes some upper rows dense near the final IDs. For a band height B and suffix width W, the last B rows cover W columns, the preceding B cover W/2 and the preceding 2B cover W/4. The resulting bit matrix needs 2BW bits. For any ordered triangle i < v < k, if (i,v) belongs to this region then both (i,k) and (v,k) belong too. A closing-edge mask therefore assigns the entire triangle to exactly one path. The ordinary traversal retains all neighbors, including high IDs which can still close triangles whose first edge lies outside the region.

The table reports selected Kron-21 medians in milliseconds during development. Widths and heights in variant names are in multiples of 1,024 vertices.

| Prototype | Total | Decision |
| --- | ---: | --- |
| `hub` | 53.046 | Uniform rectangle 32 × 16 with a 32 × 16 output tile. The same binary without the rectangle took 63.770. Extending to 64 × 32 took 62.247. |
| `hub2` | 51.611 | Paired word loads, two-way unrolling and compacting empty tasks, 64 × 16. Modes 0–4 try no compaction, compaction, eight sort bits, no grouping and forced four-mask sharing. Skipping grouping at 32 × 16 took 161.028. |
| `hub3` | 51.827 | Retried compaction and grouping. Odd modes compact, integer mode divided by two gives skipped low sort bits. Retained all column bits. |
| `hub4` | 49.933 | Three nested widths, B × W of 32 × 24. Mode bit 0 compacts and bit 1 enables four-mask sharing. |
| `hub5` | 47.838 | Replaced the upper reduction, prefix scan and compaction with direct selection of sorted run heads. Mode bit 0 enables fused selection, bit 1 forces sharing. **Rejected this version** because 16 forced configurations miscounted Orkut. The suffix was 32-aligned but could start inside a 256-bit block. |
| `hub6` | 45.095 | Suffix-relative addressing fixed Orkut. Tested eight warp shapes and unroll factors. Kept a 32 × 32 output tile built from eight m16n8k256 operations per inner block. Accumulate in registers, then apply the closing edges once. |
| `hub7` | 45.444 | 40 × 24 was fastest in this sample. The 32 × 24 option took 46.019 with less storage. Sampled incoming work to choose a shape dynamically. Orkut, Higgs and soc-LiveJournal1 favored skipping the dense pass. |
| `prod1`, `prod2` | 47.143, 47.132 | Removing empty work changed the warp-sharing decision. The first version slowed soc-LiveJournal1 from 23.516 to 27.143. Restoring sharing brought it to 22.645. |
| `hub8`, `hub9` | 52.427, 46.673 | Packing by row hurt locality. Packing by inner block preserved consecutive row loads and reduced Kron-21 peak usage from 4,568.53 to 4,376.53 MiB versus the unpacked candidate. |

In `hub6` the final variant field selects output rows × columns and unroll factor in order from zero. The eight choices were 32 × 16 with 2, 32 × 16 with 1, 32 × 32 with 1, 16 × 16 with 1, 32 × 8 with 2, 16 × 8 with 2, 32 × 32 with 2 and 32 × 16 with 4.

The first selector samples 131,072 positions in sorted U. For each run head it estimates remaining row visits avoided by each nested shape. It subtracts a cost proportional to B times W squared and requires a margin of 150 million estimated visits. Candidate (B,W) pairs in units of 1,024 vertices are (8,6), (12,8), (16,12), (24,16) and (32,24). Its largest packed region occupies 192 MiB. The selector caps it at four bytes per unique edge. These are H100 tuning choices. They affect scheduling only.

### Residual work and preprocessing

* `lanes` swept 1, 2, 4, 8, 16 and 32 tasks per warp with unroll factors 1 and 4, in that order. Mode 0 retained the earlier Tensor Core traversal. Integer AND and population count let short lists finish independently. Eight tasks per warp improved the residual pass on all four larger Kron inputs.
* `direct` tried widths 8, 4 and 16 in groups of five variants after the mode 0 control. Each group tried the general lookup, hoisting direct lookup with unroll factors 1, 2 and 4, and hoisting both direct and exact lookup. Mode 5 balanced the graph families. A warp uses four lanes for each of eight tasks. The final reduction stays 64-bit. This part of the algorithm uses ordinary integer instructions. The dense hub and packed-strip kernels use binary Tensor Cores.
* CUB's segmented radix sort with separate input and output buffers also requested a full temporary array. Passing a double buffer lets CUB alternate between the two allocations. The selected buffer remains the sorted input to later stages.

### Multi-billion-entry graphs

The original binary failed on GAP-kron while requesting 16.89 GB of segmented-sort scratch. After switching buffers, a first batching prototype still failed when allocating a 15.12 GB directory alongside the lower keys. Freeing the keys first and indexing one column per warp removed that overlap. The first attempt used the low bits of the global array index to elect a warp leader. Column starts are unaligned. That version produced 103,584,708,224 triangles and was discarded. With the actual lane ID it produced 106,873,365,648.

The first batched path processes at most 2²⁵ sorted upper entries per chunk. The two original task buffers together are bounded at 1 GiB. If a chunk splits a run, the global previous edge identifies the original head, which still reads through the run's actual end. Selection and sorting are timed for every chunk. The initial prototype included those costs in the kernel and printed zero blocks. The integrated version accounts for them as preprocessing and reports the total grid size.

A separate CUDA verifier shares parsing and vertex ordering, then sorts full 64-bit edge pairs and builds forward CSR. For each edge, a warp binary-searches the shorter remaining neighbor list into the longer one. It uses no lower index, packed suffix, task compaction or Tensor Core multiplication. It independently reproduced both 8,815,649,682 for Kron-21 and 106,873,365,648 for GAP-kron.

### Stress tests and larger batch sizes

The [extended measurements](overnight-extended.csv) record the subsequent experiments. For `giant`, `more`, `reuse` and `cluster`, variants encode B, W and the base-two logarithm of entries per batch. A zero width disables the dense pass. A leading minus one selects the automatic shape. Some variants were deliberately forced outside the heuristic's normal range.

* The usual warmup plus one run succeeded on GAP-kron. The five-run driver then exhausted the pool after two timed runs. The failing allocation requested 16,893,058,576 bytes during the upper sort. `giant` also stopped after two completed GAP-kron trials. Its CSV includes only completed runs. The allocation failure is a rejected result.
* `recovery` reused lower-key storage for the directory, drained the stream and trimmed unused pool pages on allocation failure, then retried once. Live pool usage returned to zero after each of eight measured passes on both GAP-kron and GAP-urand. All counts matched CSR. The pool retained pages for reuse.
* `more` varied the band region and batch size after recovery. Bigger batches improved locality when sorting the upper tasks. The 2²²-entry trial from `giant` took 4,831 ms in the GAP-kron kernel. At 2²⁷ entries the 32 × 24 configuration took about 2,180 ms. Omitting dense work altogether took about 2,299 ms.
* `reuse` reserved the alternate edge buffer, lower keys and masks together. After both sorts, the unused edge buffer became two arrays of 32-bit row indices. No further full-size allocation was needed to index L. The 96 × 64 configuration with 2²⁷-entry batches took about 1,920 ms in the GAP-kron kernel. Going to 112 × 80 tied that kernel time with more storage. Larger 128 × 96 and 160 × 96 regions with smaller batches were slower.
* `shape` enabled three more possible band sizes of 48 × 32, 64 × 48 and 96 × 64. GAP-kron selected 96 × 64 and Twitter7 selected 48 × 32. Friendster and GAP-urand skipped the dense work. Large shapes increased memory demand. The biggest region takes 1,536 MiB. Two 2²⁷-entry task buffers together require at most 4 GiB, excluding CUB temporary storage.
* `rank` swept zero through four extra bits of degree precision, then exact degree order in mode 5. More precise degrees slightly reduced the Kron-21 kernel from 24.692 ms with the existing buckets to 24.270 ms with exact sorting. Other kernels regressed and preprocessing showed substantial interference. Kept the original six-bit ordering.
* The CSR verifier also reproduced the counts on Twitter7 (34,824,916,864), com-Friendster (4,173,724,142) and GAP-urand (5,378). This supplies a separate check where the original executable could not run.

### Rechecking regressions

* The first pass of the 557-matrix collection used a development snapshot. The full comparison ran on one H100. Separate tests used other GPUs on the same node. I discovered that overlapping Slurm steps were initially sharing CPU affinity. For example, the five preprocessing times for hugetric-00010 ranged from 3.375 to 206.957 ms with an essentially unchanged 0.700 ms kernel. I repeated suspect comparisons on distinct cores. Both binaries then took 4.191 ms total on hugetric-00010. On great-britain_osm, totals went from 4.109 versus 8.149 in the first pass to 4.082 versus 4.083 on separate cores. The CSVs retain the original timings as well.
* The af_shell family showed a consistent small slowdown. I retested leader-only probing and bitmap packing with both direct and aggregated payload writes. Direct OR at small table sizes won over another warp match. For example, on af_shell1 the four insertion variants took 0.418, 0.423, 0.371 and 0.372 ms. The final dispatch uses direct updates below 524,288 hash slots and aggregation above that cutoff.
* On coPapersDBLP, three paired tests confirmed a slowdown from about 4.58 to 5.09 ms. The hash table overflowed, making the compressed fallback pay for a failed insertion pass. Allowing one pair of directory words per three input records enabled the bitmap occupancy check. The bounded implementation then took 3.646 ms versus 4.567 ms for the original. The unrestricted bitmap prototype was faster still but could exceed the tile budget on poorly clustered graphs.
* On mycielskian20 the largest dense region with 2²⁷-entry batches took 1,028 ms. Reducing the region alone made the result worse. Using that large region with 2²⁵-entry batches took 712 ms. The final selector keeps the smaller batches at an average of at least 256 unique edges per padded vertex. Large sparse inputs retain 2²⁷-entry batches.
* Testing alternate degree precision or multiple forced shapes in one process changes the amount of storage reserved by the CUDA pool. Total times of these sweeps can include allocation stalls and shared-host interference. The selected configurations were retested separately.

### Extremely skewed sparse graphs

The original traversal preserved ID order for the three MAWI graphs. Consecutive bitmap reuse was 87.6 to 88.0 percent, yet a few hubs generated very long scans. Approximate degree ordering reduced counting to below a millisecond on all three. I added a sample-based decision for inputs with at least 32,768 entries, at most two records per padded vertex and an endpoint collision rate at least 64 times the uniform expectation. No matrix names are used for dispatch.

For resident graphs that qualify, one pass drops an edge if either endpoint has raw degree below two. Raw degree counts duplicates, so this test can only retain extra work. On mawi_201512020330 it reduced 240,023,945 entries to 19,571,444. The next degree pass uses those surviving edges. If fewer than one edge per four original IDs remains, it selects nonzero-degree vertices before sorting and assigns their ranks at the high end of the ID range. Every retained endpoint has a rank.

The `star2` sweep compared one pass of leaf removal with just reordering. The `star3` sweep toggled a second pass in bit 0 and sorting only active vertices in bit 1. One pass plus active sorting won on all three graphs. The second pass added time even after active sorting. The selected prototype took 10.034, 18.855 and 33.163 ms respectively on the 0030, 0130 and 0330 inputs.

## Reproduction and files

Use the repository root, an H100 allocation and a new output directory. With the source at `e53c802`, the following commands build the single-GPU executable, run the regression suite and compare a representative subset. Omit graph names for the full primary-matrix sweep.

```bash
module load cuda/12.8
make -B single
python3 tests/single_gpu.py ./tribit
python3 tests/compare_single_gpu.py af6bb8e artifact/results/h100-repeat \
    kron_g500-logn21 indochina-2004 mawi_201512020330 twitter7
```

The comparison script builds both revisions privately, alternates the order of the two executables between graphs, sets a 160-second timeout per process and saves each raw log. Inspect the old and new status fields separately for allocation errors, unstable counts or timeouts. A reference failure prevents a speedup calculation. Rerun a suspected regression on an otherwise idle node before attributing it to the code.

The repository contains the two sweep CSVs, the development collection CSV, the focused rechecks and the final large-graph CSV. The local ignored directory `artifact/results/night-20261225/` contains the experimental source snapshots, per-run logs and scripts. These archives include rejected and deliberately forced variants for diagnosis. Use the committed CUDA program for regular benchmarks.
