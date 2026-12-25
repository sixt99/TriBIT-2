# TriBIT-2 single-GPU optimization, second round

25 December 2026 on MareNostrum. The baseline is TriBIT-2 `4ce64a6` from the [first round](overnight-2026-12-25.md). The bitmap changes are in `18356d7`, the ranking and grouping changes in `789760c`, and the final measured source in `82afd90`. Each paired comparison uses the start of this round as its baseline. Prototype sweeps have their own controls.

## Final H100 results

The final comparison used one H100 on `as01r1b07` in SBATCH allocation `50559038`. All 54 pairs matched. The median speedup was 1.035× on this selected sample, which overrepresents graph families used in tuning. The full collection was checked separately for counts.

Times are in milliseconds. One warmup preceded five measured calls on a loaded input for each binary. Total is the median of the five sums of preprocessing and counting. Component medians need not sum to that value. Speedup is the old median total divided by the new median total. Matrix parsing, upload, warmup and the final pool query are excluded. [All 54 pairs](round2-final.csv) include old kernel times, status and peak bytes used in the default CUDA memory pool. Peak usage excludes host memory and device allocations outside that pool.

| Graph | Old total | New prep | New count | New total | Speedup | Triangles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mawi_201512020030 | 10.016 | 3.897 | 0.167 | 4.064 | 2.465× | 6 |
| mawi_201512020130 | 18.838 | 7.313 | 0.272 | 7.584 | 2.484× | 10 |
| mawi_201512020330 | 33.179 | 13.499 | 0.824 | 14.323 | 2.316× | 26 |
| coPapersDBLP | 3.644 | 0.789 | 1.239 | 2.032 | 1.793× | 444,095,058 |
| coPapersCiteseer | 1.267 | 0.662 | 0.603 | 1.265 | 1.002× | 872,040,567 |
| kron_g500-logn18 | 3.255 | 2.236 | 0.893 | 3.132 | 1.039× | 687,677,667 |
| kron_g500-logn19 | 7.521 | 4.606 | 2.653 | 7.284 | 1.033× | 1,625,559,121 |
| kron_g500-logn20 | 18.099 | 9.669 | 7.847 | 17.521 | 1.033× | 3,803,609,518 |
| kron_g500-logn21 | 45.351 | 19.492 | 24.650 | 44.137 | 1.028× | 8,815,649,682 |
| GAP-kron | 2,856.487 | 754.611 | 1,922.168 | 2,676.715 | 1.067× | 106,873,365,648 |
| GAP-urand | 1,445.787 | 841.607 | 317.215 | 1,158.808 | 1.248× | 5,378 |
| twitter7 | 1,034.825 | 417.991 | 527.641 | 945.618 | 1.094× | 34,824,916,864 |
| com-Friendster | 1,547.113 | 653.158 | 728.175 | 1,381.333 | 1.120× | 4,173,724,142 |
| mycielskian20 | 711.765 | 240.764 | 470.869 | 711.655 | 1.000× | 0 |
| com-Orkut | 59.096 | 31.110 | 25.050 | 56.160 | 1.052× | 627,584,181 |
| com-LiveJournal | 17.967 | 8.590 | 9.303 | 17.899 | 1.004× | 177,820,130 |
| soc-LiveJournal1 | 21.977 | 17.251 | 4.165 | 21.416 | 1.026× | 285,730,264 |
| ljournal-2008 | 26.270 | 15.415 | 9.339 | 24.736 | 1.062× | 411,155,444 |
| wiki-topcats | 14.065 | 6.375 | 6.932 | 13.308 | 1.057× | 52,106,893 |
| hollywood-2009 | 27.185 | 9.759 | 15.629 | 25.391 | 1.071× | 4,916,374,555 |
| wb-edu | 9.474 | 6.498 | 2.735 | 9.233 | 1.026× | 254,718,147 |
| sx-stackoverflow | 13.141 | 9.792 | 2.829 | 12.621 | 1.041× | 114,206,974 |
| wikipedia-20070206 | 18.528 | 13.499 | 4.190 | 17.691 | 1.047× | 102,434,918 |
| indochina-2004 | 7.905 | 4.995 | 2.609 | 7.606 | 1.039× | 60,115,561,372 |
| af_shell4 | 0.359 | 0.297 | 0.049 | 0.346 | 1.038× | 56,179,160 |
| Queen_4147 | 8.827 | 7.297 | 1.336 | 8.632 | 1.023× | 1,918,008,109 |
| Serena | 2.149 | 1.616 | 0.532 | 2.148 | 1.000× | 224,741,677 |
| uk-2002 | 15.334 | 9.760 | 5.586 | 15.345 | 0.999× | 4,451,687,605 |
| arabic-2005 | 33.574 | 19.317 | 14.351 | 33.668 | 0.997× | 36,895,360,842 |

Kron-21 preprocessing moved from 20.680 to 19.492 ms. Its counting kernel moved from 24.671 to 24.650 ms. GAP-kron preprocessing moved from 937.877 to 754.611 ms, with a kernel of 1,918.735 versus 1,922.168 ms. The objective was the combined GPU time.

Seven final medians were slightly slower. These were gupta2, Kron-16, Kron-17, cage13, eu-2005, uk-2002 and arabic-2005. The largest relative change was 0.83% on Kron-16 (0.847 to 0.854 ms). The largest absolute change was 0.094 ms on arabic-2005, where the smaller hash table also saved 1.55 GB of peak pool storage. Tiny differences are sensitive to run order and timing variation. No claim of a universal speedup follows from these results.

On com-LiveJournal, the final pair was 17.967 to 17.899 ms. The slice ranking change addressed the earlier slowdown described below. On mycielskian20 the full-degree path preserved baseline time. GAP-kron used 65.59 GB of pool memory. The large graph runs still need a sufficiently free GPU.

## Development comparisons

The first allocation, `50557081` on `as01r1b31`, covered the prototype sweeps and the [49 pairs for `789760c`](round2-paired.csv). Its median speedup was 1.026×. The final candidate adds sampled ranks for whole slices and large batches. The two allocations used separate processes and fresh warmups.

In the intermediate 49-graph comparison, Kron-21 preprocessing fell from 20.664 to 19.539 ms. Its kernel moved from 24.663 to 24.646 ms. On Kron-18, 19 and 20, kernel time increased by 0.013, 0.052 and 0.055 ms respectively, outweighed by preprocessing savings. On Orkut and Indochina, counting increased by 0.042 and 0.023 ms respectively. The selection objective was total GPU time. Small changes in either direction need repeated measurements.

### Checking for regressions

Eight pairs initially had a ratio below one. I repeated those and six additional pairs three more times, reversing each graph’s original order on repeats one and three. The [additional measurements](round2-rechecks.csv) use the same binaries. Below are medians of the four process medians per version, including the first pair.

| Graph | Old ms | New ms | Speedup |
| --- | ---: | ---: | ---: |
| higgs-twitter | 5.095 | 5.088 | 1.001× |
| coPapersDBLP | 3.650 | 2.034 | 1.795× |
| coPapersCiteseer | 1.265 | 1.269 | 0.996× |
| com-LiveJournal | 17.998 | 18.331 | 0.982× |
| hollywood-2009 | 27.202 | 27.228 | 0.999× |
| cage14 | 7.681 | 7.681 | 1.000× |
| wb-edu | 9.451 | 9.455 | 1.000× |
| kron_g500-logn21 | 45.316 | 44.166 | 1.026× |
| com-Orkut | 59.071 | 56.189 | 1.051× |
| nlpkkt160 | 10.800 | 10.814 | 0.999× |
| indochina-2004 | 7.885 | 7.602 | 1.037× |
| uk-2002 | 15.334 | 15.338 | 1.000× |
| mawi_201512020330 | 33.171 | 14.319 | 2.316× |
| arabic-2005 | 33.570 | 33.562 | 1.000× |

## What changed

### Compact vertices after pruning

The pruning pass used a 32-bit counter for every original ID. It now uses two bitmaps. In each warp one lane per equal endpoint marks the ID as seen. A prior occurrence or multiple matching lanes makes the ID eligible. A relaxed atomic read skips updates once the eligibility bit is set. Only the transition from zero to one matters and no thread clears a bit. The selection kernel runs later on the same stream.

Every triangle uses at least two incident records at each endpoint. Duplicate or reversed records can keep extra vertices, but the subsequent OR and unique operations preserve simple-graph semantics. A scan over eligible word populations provides a base ID per word. The popcount of lower bits within that word gives a unique, order-preserving ID. The next ranking and sorting passes use the compact padded dimension, leaving the resident input and its original dimension intact for subsequent runs.

On MAWI 0330, 240,023,945 records became 19,571,444 records on 1,974,022 eligible IDs. Peak pool use fell from 7.46 to 4.00 GB. On 0030 and 0130 the corresponding peaks fell from 2.25 to 1.19 GB and 4.22 to 2.24 GB.

### Indexing and storage

On a resident input the flat bitmap already measures exact tile occupancy before allocating payloads. We now allow one occupied tile per 16 input records there. Each tile needs 256 bytes of masks, four bytes of flags and a 16-byte descriptor. The directory remains capped at one pair of words per three records. The total is bounded by roughly 20 bytes per input record for these arrays, plus sentinels. Nonresident inputs keep their previous limit.

For coPapersDBLP, 821,301 tiles exceeded the old 544,490-slot cutoff. The revised limit is 952,858. This graph now stays on the hash-free strip kernel and avoids the compressed fallback. Its old dispatch already checked a flat bitmap before falling back. Its speedup therefore measures the benefit of finishing on that path.

Larger directories still use hashing. For resident inputs with at least 16 records per padded vertex and at least 84% sampled adjacent bitmap reuse, the table now has one slot per 38 records. The previous ratios of 1/28 and 1/24 remain for less favorable cases. Failed builds still fall back to the exact compressed traversal. Indochina peak pool use fell from 3.41 to 2.92 GB.

### Kron and task grouping

Dense, scattered, resident inputs with at least eight million records, at least 32 records per padded vertex and under 12.5% adjacent bitmap reuse can use sampled vertex ranking. When vertex ordering is selected, four consecutive edges per 32 estimate the degrees. The seven-bit key has four subranges per power of two for larger degrees. All vertices receive a rank, including those absent from the sample. Every edge participates in the subsequent packing and counting.

The resident fused traversal now uses the low 16 bits of the column for grouping when the full key is 17 or 18 bits. This limits sorting cost. A task retains its full column ID and both neighbor bounds. The kernel still uses those exact values. Larger batched graphs retain the full sort. Kron-21 itself uses 16 column bits already, so its improvement comes from ranking. Orkut benefits from the shorter grouping key.

## Experiments and rejected changes

The [sweep table](round2-sweeps.csv) records 1,216 graph and variant pairs across 57 matrices, with 6,080 measured calls. All retained rows have five consistent counts matching the saved references. The variants share a process and use alternating forward and reverse order. Mode zero is the control within each sweep. Instrumented controls can differ from the shipping binary. The paired measurements above determine the final speedups.

### Bitmap indexing, hashing and pruning

| Sweep | Variants and decision |
| --- | --- |
| trial, strip graphs | Modes 1–3 allow one tile per 16, 12 or 8 records. Modes 4 and 5 keep 16 but permit one directory pair per two records or per record. DBLP improved from 3.647 to 2.044 ms with the smallest expansion. Expanding the directory on af_shell4 increased 0.361 to 0.390 ms. Kept only the occupancy change. |
| levels | Two exact bitmap levels with a prefix and popcount at each. Modes 1 and 2 reread edges to mark leaves, 3 and 4 save a list of word updates. Odd modes write payloads directly and even modes combine matching updates. Indochina counting fell from 2.576 to 2.444 ms in mode 2, while preprocessing rose from 5.295 to 7.533 ms. Saving the list cost more. Rejected all four. |
| triangle | Compared a wider flat directory with a triangular layout that omits whole words below the diagonal. DBLP measured 2.037 and 2.026 ms. The triangular layout took 0.264 ms on mip1 against 0.249 for the control. Retained the simpler flat layout. |
| hash | Groups of four use the original capacity then divisors 38, 48 and 56. Within each group, compare the original mix with 32-bit multiply and XOR, multiply and add, and a shifted XOR variant. No consistent reason to change the hash function. |
| capacity | Original hash function at the original ratio and divisors 38, 48 and 56. UK-2002 rose from 15.426 to 53.242 ms at 48. Serena rose from 2.208 to 6.598 ms at 56. Chose 38 with the density and locality checks above. The first measurements with 38 were 7.753 ms on Indochina versus 8.100 and 8.773 ms on Queen_4147 versus 8.984. |
| prune | Mode 1 filters by ballot-packed degree flags. Mode 2 adds ID compaction. Mode 3 sets flags as counters reach two. Mode 4 uses two bitmaps directly. Mode 5 compacts but omits the second degree ranking. MAWI 0330 totals in order from mode zero were 33.180, 33.192, 30.966, 30.427, 19.355 and 56.209 ms. Kept ranking after compaction. |
| prune2 | Each endpoint chooses direct bitmap updates, warp grouping by word or a relaxed read of the eligibility bit before updating. Mode is three times the first choice plus the second, numbered from zero. The last choice for both endpoints won on all three MAWI inputs. Mode 8 took 14.343 ms on 0330. |

### Kron and other degree-ranked graphs

| Sweep | Variants and decision |
| --- | --- |
| trial, residual graphs | Modes 0–2 use 8, 4 and 16 interleaved tasks per warp. Modes 3–5 use 4, 8 and 16 contiguous tasks. Modes 6 and 7 unroll exact lookup by 2 and 4. Modes 8–11 place additional direct masks in unused words before the exact bitmap directory for frequent high IDs. They use 8, 8, 4 and 16 tasks, with two-way unrolling in mode 9. The instrumented control also writes the extra masks. No improvement over 45.561 ms on Kron-21. |
| scatter | Count per-column tasks and scatter them directly from sorted U. Modes 1 and 2 use exact columns, 3 and 4 pair adjacent columns. Even modes combine warp updates. Orkut improved from 59.176 to 55.016 ms in mode 2, but Kron-21 rose from 45.245 to 48.926. The simpler shortened radix key also helped Orkut. |
| swizzle | Reorder hub blocks for spatial reuse. The tested grid tiles in blocks were 8×8, 16×8, 32×8, 64×8, 32×16, 64×16, 64×32, 128×32 and 32×32. The last two variants repeat 32×16 and 64×16 with two-way unrolling. Shapes incompatible with the grid revert to ordinary order. Best alternative on Kron-21 was 45.912 ms against 45.244. |
| tiers | Control and a repeat of three hub bands, then a fourth narrower suffix through eight band heights. Width factors 75%, 87% and 100% each pair with height factors 75%, 87%, 100%, 112% and 125%. Round widths to 2,048 and heights to 1,024. The fourth tier at the original width and 87% height took 45.907 versus 46.108 ms on Kron-21, with mixed results elsewhere. Rejected. |
| compact | Mode 1 sorts 64-bit column and index pairs for an indirect read. Mode 2 gathers the original records after sorting. Kron-21 rose from 44.972 to 48.137 and 47.072 ms. Modes 3–7 omit one to five high sort bits. Dropping one bit on Orkut improved 56.714 to 53.965 ms. Dropping two on soc-LiveJournal1 improved 21.391 to 20.500. |
| narrow | Tested 32-bit lane subtotals with 64-bit reduction, then 32-bit warp reductions on bounded inputs. Direct loop unroll factors were 4, 4, 4, 8, 8, 2, 4, 8, 4 and 1. Modes 3 and 5 unroll exact lookup twice. Modes 7 and 8 use four tasks, mode 9 uses 16 and the rest use eight. None beat the 44.928 ms Kron-21 control. Kept 64-bit accumulation. |
| sample | Modes 1–4 use every second, fourth, eighth or sixteenth edge to estimate degrees. Modes 5–8 vary the offset in each interval. Modes 9–11 retain all edges with two, three or four bits below the leading bit of each degree. Sampling helped Kron but sometimes hurt Orkut. |
| adjust | Combine the shorter grouping key with four strides per group, 2, 4, 8 and 16. Groups take 1, 4 or 32 consecutive records per sample. Long contiguous samples raised Orkut to 69.081 ms from 57.981. Four records per 32 reached 44.009 ms on Kron-21. Kept sampling conditional on input structure. |
| fine | Combine four consecutive records per sample with strides 4, 8 or 16. Each stride tries one, two or three additional degree bits. Mode 5 combines stride eight and two additional bits. It gave the best median across the tested choices on each of Kron-18 through Kron-21. The 43.786 ms Kron-21 sweep result is a tuning observation. The separately built paired run is the reported result. |

### Follow-up on whole slices and large batches

The reverse-order checks put com-LiveJournal at 18.331 ms against 17.998, a reproducible 1.8% slowdown in the first integrated candidate. Most of the difference was in preprocessing. The selector ranks complete 32-vertex slices for this input. The first sampled-vertex optimization left that path unchanged.

* In `slice`, modes 0–6 use one sample per 1, 2, 4, 8, 16, 32 or 64 records to estimate slice degrees. On com-LiveJournal the control took 18.086 ms, stride 16 took 17.397 and stride 32 took 17.367. The same stride-16 comparison was 27.125 to 25.298 on Hollywood and 26.174 to 24.459 on ljournal-2008. The non-slice controls use unchanged ordering.
* In `slicefine`, groups of three compare full degrees, stride 4 and stride 16. The groups use one, two or four degree bins per power of two. Stride 4 with four bins gave 16.720 ms on com-LiveJournal, but 27.016 ms on Hollywood. The original wider bins with stride 16 took 17.335 and 25.345 ms respectively. The intermediate `fix` build narrowed the bins and sampled every fourth edge only when fewer than half the neighboring pairs shared masks and the input had at least eight records per vertex. It recovered com-LiveJournal but missed opportunities on Hollywood and wb-edu. The final choice keeps the wide bins and uses stride 16 for resident slice inputs of at least eight million records with at least four records per vertex and less than 75% adjacent bitmap reuse.
* In `giant`, modes 0–2 group batched tasks by all column bits, 3–5 keep up to 20 bits and 6–8 use 16 bits. Within a group the degree pass uses all edges, four of every 16 or four of every 32. GAP-kron went from 2,855.696 to 2,676.818 ms with the last sample and full keys. Twitter7 went from 1,034.697 to 945.580. Limiting both to 16 bits gave 2,670.628 and 930.145 ms, but increased the GAP-kron kernel from 1,921.882 to 1,953.693 ms compared with full keys. Retained full keys for batch locality.
* In `batchcheck`, the full-key variant was repeated against full degrees on five large graphs. All five counts matched. GAP-urand improved from 1,446.322 to 1,159.299 ms and Friendster from 1,548.829 to 1,383.036 ms. The mycielskian20 kernel increased from 470.445 to 591.083 ms and erased the preprocessing gain. Its total grew from 711.500 to 809.180 ms. The final selector keeps exact degrees for this density range. It samples only batched graphs with at least eight and fewer than 256 records per padded vertex and under 12.5% adjacent bitmap reuse. Highly clustered inputs keep full degrees.

## Verification and method

* All [557 primary matrices](round2-collection.csv) present on MareNostrum matched the saved counts. This checks equivalence to the first round, including its independent forward-CSR cross-checks for the largest problem cases. It does not independently prove every historical reference. GAP-kron returned 106,873,365,648, GAP-urand 5,378, com-Friendster 4,173,724,142 and Twitter7 34,824,916,864.
* The collection driver invoked the production entry point with a fresh parser state for every file. Small matrices shared a process in groups of up to 20. It synchronized each call, checked that the default CUDA pool had zero live bytes and trimmed retained pages between inputs. Each graph used one warmup and one measured call. These runs verified counts only. There was no second full timing comparison in this sweep.
* The final standalone build passed all 51 cases in `tests/single_gpu.py`. New cases cover a sparse strip crossing the old tile limit, a shuffled star with a clique spanning bitmap words, a star plus a matching, and a 17-bit column index with a 4,097-vertex clique and 114,688 additional vertices. The tests use small CPU forward sets or known formulas. The wide case must yield 11,453,360,128 triangles.
* Compute Sanitizer memcheck and synccheck each returned zero errors on eleven fixtures. These included the four new cases, two other dense hub graphs, both strip formats, both overflow paths and a star with duplicate edges. A separate trace of the intermediate build confirmed the 2,049-tile test fit its 2,560-tile budget, the shuffled star compressed to 32 padded IDs and the wide case grouped 86,324 tasks using the shortened key.
* The final driver used CUDA 12.8 with C++20, O3 and sm_90. The source SHA-256 was `2b0ec47071b42d0981fe9944700cb974ab73ca37af0fce87a221b1f63a8a97cc`. The timing wrapper changes the driver to repeat the measured call and query pool usage. Baseline and final binaries use the same wrapper. The first 25-graph comparison of the bitmap build overlapped a sorting sweep. I discarded both timing sets and repeated them serially. Interleaved diagnostics also split three prototype measurements in the first strip tests. Those runs were repeated with separate output streams.
* In the isolated 25-pair bitmap check, MAWI 0330 moved from 33.186 to 14.308 ms, DBLP from 3.644 to 2.032 and Kron-21 from 45.330 to 45.343. A subsequent 18-pair prototype combined the shorter grouping key with six-bit sampled ranks and measured 44.277 ms on Kron-21. The final paired comparison uses seven-bit sampled ranks and the revised hash size.

### Repeat on an allocated H100

Use a fresh output directory from the repository root at revision `82afd90`. Run serially on one GPU. Omitting graph names from the comparison command requests all primary graphs.

```bash
module load cuda/12.8
make -B single
python3 tests/single_gpu.py ./tribit
python3 tests/compare_single_gpu.py 4ce64a6 artifact/results/round2-repeat \
    kron_g500-logn21 com-Orkut coPapersDBLP indochina-2004 mawi_201512020330
```

Per-variant sources, original logs, excluded runs, and the collection and repeat drivers are archived locally under `artifact/results/round2-20261225/`. The Git repository carries the result tables and production source. Experimental configurations deliberately force choices outside the normal dispatch conditions. The input limit remains 2³¹ − 1 non-loop records. The heuristics were tuned on this H100 and may have different tradeoffs on other devices or input orderings.
