# Report section: domain decomposition geometries (slab, pencil, cube)

Draft for the report. All numbers come from `results/*.csv` (N = 200, 100 Jacobi iterations, `--tol 0`, Intel Xeon E5-2650 v4, 2 sockets x 12 cores per node, `hpcintro` queue, ranks pinned with `--bind-to core`). Points are the mean of 3 repetitions unless noted; the repetition spread is below 2 % except where stated. Figures are in `plots/`.

## 1. Question and approach

The assignment asks for different domain decompositions of the 3D grid using a Cartesian process map. We compare three layouts of P ranks, all produced by the same code (`main_mpi_cart.py`, `poisson/decomposition.py`) with a process grid `--dims Px Py Pz`:

- **slab** (P x 1 x 1): cuts along i only; each rank has 2 neighbours
- **pencil** (Px x Py x 1): cuts along i and j; up to 4 neighbours
- **cube** (Px x Py x Pz): cuts along all axes; up to 6 neighbours

Each rank holds its block plus one ghost layer per side; before every sweep it exchanges the faces with its neighbours (`MPI_Sendrecv` per axis and direction). The i-faces are contiguous in memory (C order); j- and k-faces are strided and are copied into contiguous buffers before sending.

![Layouts](../plots/decomposition_layouts.svg)

## 2. Expectations (written before the experiments)

Computation per rank scales with the volume N^3/P of its block, communication with the area of its faces. For a balanced process grid, the values sent per rank per sweep and the ratio to the owned points are:

| layout | halo values per sweep | halo / owned point | N=200, P=24 | N=200, P=48 |
|---|---|---|---|---|
| slab | 2 N^2 (independent of P) | 2P/N | 0.24 | 0.48 |
| pencil | about 4 N^2 / sqrt(P) | 4 sqrt(P)/N | about 0.10 | about 0.14 |
| cube | about 6 N^2 / P^(2/3) | 6 P^(1/3)/N | about 0.09 | about 0.11 |

(The last two columns use the actual process grids of the runs: 6x4x1 / 4x3x2 at P=24, 8x6x1 / 4x4x3 at P=48.)

![Predicted halo traffic](../plots/decomposition_halo_volume.svg)

Hypotheses:

1. The slab communicates the most per point and falls behind at large P; the cube communicates the least.
2. The cube pays for this with more messages (6 instead of 2) and packing of strided faces, so its advantage may be smaller than the volume argument suggests.
3. Jacobi is memory-bandwidth bound (about 0.125 flop per byte), so on one node the ranks compete for memory bandwidth; this should limit scaling more than MPI does.
4. Rank placement (which ranks share a socket's memory controller) can matter as much as the geometry.

## 3. Correctness

The result must not depend on the program or the layout. `jobs/correctness.sub` runs every NumPy implementation to convergence (tol 1e-6) for N=30 and N=31 (N=31 is not divisible by most process grids, so it tests uneven splits): `main_mpi.py`, `mpi_nonblocking.py` and `mpi_nonblocking_improved.py` with 2 and 4 ranks, and `main_mpi_cart.py` with the grids 1x1x1, 4x1x1, 1x4x1, 1x1x4, 2x3x1, 3x1x2, 2x2x2, 3x2x2 and 4x3x2. `tests/check_correctness.py` compares each run with the sequential solver: all 32 runs need the same number of iterations (680 for N=30, 724 for N=31) and give the same final ||du||_2 and max error (3.416452e-03 and 3.218168e-03) to at least 7 significant digits (`results/correctness.csv`). A separate halo-exchange test checked every ghost value for several grids including uneven splits. In all timing runs (100 iterations, not converged) the max error is identical across layouts (0.952).

## 4. Results

### 4.1 One node, ranks filled core by core (`--map-by core`)

![Scaling one node](../plots/decomp_scaling.svg)

Single rank: 46.5 Mlup/s. At 24 ranks: slab 506, pencil 514, cube 517 Mlup/s, i.e. a speedup of about 11 (efficiency about 46 %). The three layouts are within 1-3 % of each other at every P (spread between repetitions about 1 %). Between 8 and 12 ranks the performance is flat (about 245 -> 255 Mlup/s).

### 4.2 Rank placement matters more than geometry (one node)

![Placement](../plots/decomp_placement.svg)

| P | map-by core (fills socket 0 first) | map-by socket (alternates sockets) |
|---|---|---|
| 4 | 185 | 205 |
| 8 | 245 | 367 |
| 12 | 255 | 450 |
| 16 | 335 | 470-490 |

With `--map-by core`, 8 ranks sit on one socket and share its memory bandwidth; spreading them over both sockets gives about +50 % at P=8 and about +75 % at P=12 (same layouts, same code). This explains the plateau between 8 and 12 ranks in 4.1. At P=16 with socket mapping the slab is about 4 % behind pencil and cube (470 vs 490); otherwise the layouts are equal within about 1 %.

The same experiment at larger sizes (`jobs/mpi_placement_large.sub`, 30 iterations, 3 repetitions, spread below 1 %):

![Placement, large N](../plots/decomp_placement_large.svg)

| N | P | map-by core | map-by socket | gain |
|---|---|---|---|---|
| 400 | 4 | 162 | 178 | +10 % |
| 400 | 8 | 230 | 320-323 | +40 % |
| 400 | 12 | 243 | 411-412 (slab 402) | +70 % |
| 400 | 16 | 322-339 | 485-487 (slab 452) | +45 % |
| 600 | 8 | 230-232 | 324-325 | +40 % |
| 600 | 12 | 242-243 | 413-416 | +70 % |
| 600 | 16 | 321-323 | 454-461 | +40 % |

The effect is the same at N=400 and N=600 as at N=200, so it does not depend on the problem size, and with core mapping the plateau at P=8-12 (230 to 243 Mlup/s) is again visible. At N=400 and P=16 the slab with socket mapping is 7 % behind pencil and cube (452 against 487); at N=600 all three layouts are within 2 %.

### 4.3 Two nodes, ranks spread evenly over the four sockets

Two nodes (2 x 24 cores), 6 ranks per socket at P=24 and 12 per socket at P=48 (`jobs/mpi_socket2n.sub`).

![Two nodes](../plots/decomp_socket2n.svg)

| P | slab | pencil | cube |
|---|---|---|---|
| 24 | 1094 | 1190 | 1163 |
| 48 | 1387 | 1610 | 1540 |

Relative to the single rank this is a speedup of 24 / 26 / 25 at P=24 and 30 / 35 / 33 at P=48 (best efficiency 72 % at P=48). Here the layouts separate: the slab is 8 % behind the best at P=24 and 14 % behind at P=48. Pencil and cube are within 4-5 % of each other, with the pencil ahead.

Per-rank time split (first repetition, mean over ranks, N=200). "Communication" includes waiting for neighbours.

| layout | P | compute [s] | communication [s] | comm share |
|---|---|---|---|---|
| slab | 24 | 0.494 | 0.231 | 32 % |
| pencil | 24 | 0.527 | 0.145 | 22 % |
| cube | 24 | 0.540 | 0.155 | 22 % |
| slab | 48 | 0.285 | 0.262 | 48 % |
| pencil | 48 | 0.313 | 0.192 | 38 % |
| cube | 48 | 0.355 | 0.169 | 32 % |

### 4.4 Larger problems: N = 400 and N = 600

N = 200 was judged too small, so the comparison was repeated with N = 400 (64 M points, about 1 GB for u and u_old) and N = 600 (216 M points, about 3.5 GB). To keep the runs short they use 30 iterations; Mlup/s does not depend on the iteration count. Ranks are spread over the sockets (`--map-by socket` on one node, `--map-by ppr:K:socket` on two nodes, 3 repetitions, repetition spread below 1 % in all but one point; jobs `mpi_large_{base,node,2n}.sub`, data `results/mpi_large_*.csv`). The single-rank reference is 47.3 Mlup/s (N=400) and 48.1 Mlup/s (N=600), the same as at N=200 (46.5).

![One node, large N](../plots/decomp_large_node.svg)

One node (Mlup/s, mean of 3):

| N | P | slab | pencil | cube |
|---|---|---|---|---|
| 400 | 8 | 321 | 328 | 332 |
| 400 | 12 | 415 | 429 | 429 |
| 400 | 24 | 526 | 545 | 550 |
| 600 | 8 | 330 | 332 | 331 |
| 600 | 12 | 431 | 433 | 429 |
| 600 | 24 | 514 | 514 | 508 |

At P=24 the speedup is about 11.5 at N=400 and 10.7 at N=600 (efficiency 45-48 %). At N=400 the slab is 3-4 % behind; at N=600 the three layouts are within 1.5 %.

![Two nodes, large N](../plots/decomp_large_2n.svg)

Two nodes, 4 sockets (Mlup/s, mean of 3, and share of the time spent communicating):

| N | P | slab | pencil | cube | comm share slab / pencil / cube |
|---|---|---|---|---|---|
| 400 | 24 | 894 | 938 | 923 | 8 % / 5 % / 7 % |
| 400 | 48 | 976 | 1076 | 1063 | 14 % / 12 % / 10 % |
| 600 | 24 | 846 | 863 | 856 | 7 % / 4 % / 4 % |
| 600 | 48 | 970 | 1031 | 1026 | 13 % / 4 % / 6 % |

At P=48 the slab is 9 % (N=400) and 6 % (N=600) behind the pencil; pencil and cube are within about 1 % of each other. The best speedup relative to one rank is 22.7 at N=400 (P=48, pencil, 47 % efficiency) and 21.4 at N=600 (45 %); at P=24 the pencil reaches 19.8 (83 %) at N=400 and 17.9 (75 %) at N=600.

Mean compute time per rank, first repetition (slab / pencil / cube, P=48): N=400: 1.58 / 1.56 / 1.63 s; N=600: 5.60 / 6.06 / 5.95 s. Communication per rank (P=48): N=400: 0.26 / 0.22 / 0.19 s; N=600: 0.82 / 0.23 / 0.36 s.

## 5. Discussion

**Hypothesis 1 (slab falls behind, cube communicates least): supported, but only when the network is involved and the node's memory bandwidth is not the limit.** On a single node with core mapping (4.1) the three layouts are equal within a few percent because the compute is bandwidth-limited and shared-memory messages are cheap. With ranks spread over four sockets and two nodes (4.3) the slab spends the largest share of its time communicating (48 % at P=48 against 38 % and 32 %), and is 8-14 % slower. The communication time per rank follows the order of the predicted halo volume (slab > pencil > cube); the cube has the lowest communication time at P=48 (0.169 s against 0.192 s and 0.262 s).

**Hypothesis 2 (cube advantage reduced by overheads): partly supported, with a different cause than expected.** The cube communicates less than the pencil but is still slower at P=48 (1540 against 1610). The table shows why in these runs: its compute time per rank is higher (0.355 s against 0.313 s for the pencil and 0.285 s for the slab at P=48; the same ordering at P=24). This is the size of the difference in total time. A plausible reason is that the Jacobi kernel works on contiguous lines along k: the slab and pencil keep k complete (200 points), the cube cuts k into 66-67 points, which makes the inner loops shorter and the memory access less efficient. We have not tested this directly (it would need a run with the same block volume but different k-length), so it remains an explanation, not a result. Packing cost and message count (more messages for the cube) are part of its communication time, and the total is still lowest; so for our sizes they do not outweigh the smaller halo.

**Larger N (4.4) changes the picture in two ways.** First, the share of time spent communicating falls clearly (at P=48 from 32-48 % at N=200 to 10-14 % at N=400 and 4-13 % at N=600), because the halo grows as N^2 and the work as N^3. The layouts therefore move closer together: the slab's deficit is 9 % at N=400 and 6 % at N=600 (14 % at N=200), and pencil and cube stay within about 1 %. Second, the ordering of the compute times from N=200 does not repeat: the cube was the slowest at N=200 and N=400 (1.63 against 1.56 s at N=400, P=48), but at N=600 the pencil is the slowest (6.06 against 5.95 s for the cube, 5.60 s for the slab). The explanation with shorter k-lines for the cube is therefore not supported consistently by the data; we withdraw it as an explanation and only report the measured numbers (first repetition only, differences of a few percent). The slab at N=600 and P=48 has by far the largest communication time (0.82 s against 0.23 s for the pencil), in line with the halo-volume prediction.

**Hypothesis 3 (memory bandwidth limits scaling): supported.** On one node, 8-12 ranks barely improve with core mapping, and spreading the ranks over both sockets gives +50 % to +75 % at the same P (4.2). The measured traffic under the course convention (64 bytes per update) at P=48 is 1610 Mlup/s = 103 GB/s, about 51 GB/s per node; the STREAM measurement of the group (`results/stream.csv`) gives a Triad bandwidth of about 91 GB/s per node with 24 threads spread over both sockets (about 46 GB/s with 12 threads on one socket, which shows the same placement effect as 4.2). Our best two-node run (N=400, P=48, pencil, 1076 Mlup/s) corresponds to about 34 GB/s per node under the 64 byte convention, i.e. roughly 38 % of the STREAM value. This is a rough comparison only: the NumPy kernel makes several passes over the arrays and creates temporary arrays, so its real memory traffic is larger than 64 bytes per update, and the share of the hardware limit is therefore higher than 38 %.

**Hypothesis 4 (placement as important as geometry): supported, and stronger than expected.** Placement changed performance by up to a factor of 1.8 (P=12), geometry by at most 14 %. A fair comparison of layouts therefore needs the same placement; the geometry effect is visible only after the placement is chosen well (4.3).

**Practical conclusion for our sizes (N=200, up to 48 ranks):** use a decomposition that cuts at least two axes once communication starts to matter (P=24 or more, or when the network is involved); the pencil is the best or equal-best choice in all our measurements, the cube is close behind, and the slab is acceptable only at small P. Rank placement should be fixed first.

## 6. Limitations and open points

- The first comparison used N=200, which is small for this course; N=400 and N=600 (4.4) were added with 30 iterations. A run at N=300 and P=48 (included in `results/mpi_socket2n.csv`) had very large repetition spread (e.g. slab 378-940 Mlup/s) and cannot be used; the cause was not investigated (possibly interference from other jobs on the shared nodes or the network). The later N=400/600 runs were steady (spread below 1 %).
- 3 repetitions per point, in a few sessions on a shared cluster; the repetition spread is shown in the plots, but differences below about 3 % (for example pencil against cube at P=24) should not be over-interpreted.
- Process grids were chosen by hand (largest factor on axis 0); other grids with the same P (for example 1x1x4 is a slab along k) can perform differently: at N=30, P=4 a slab along k ran at 85 Mlup/s, against 126 Mlup/s along i. We did not scan grid shapes at N=200.
- The compute/communication split is from `MPI_Wtime` around the exchange and the kernel, first repetition only; communication includes waiting caused by imbalance (the uneven N/P split is at most one layer).
- No non-blocking communication or MPI derived datatypes (faces are packed by copies); overlap of communication and computation could shift the picture in favour of the cube/pencil.
- The comparison with STREAM is rough (see Hypothesis 3); we did not measure the real memory traffic of the kernel.
- The default (blocking, NumPy) code path was used for all runs; the non-blocking exchange and the Numba kernels added by the group were not part of this comparison.

## 7. Reproduce

```
bsub < jobs/mpi_decomp.sub      # one node, slab/pencil/cube, core mapping   -> results/mpi_decomp*.csv
bsub < jobs/mpi_placement.sub   # core vs socket mapping                     -> results/mpi_placement_*.csv
bsub < jobs/mpi_multinode.sub   # two nodes, mapping per node (preliminary)  -> results/mpi_multinode.csv
bsub < jobs/mpi_socket2n.sub    # two nodes, spread over sockets, rank times -> results/mpi_socket2n*.csv
bsub < jobs/mpi_placement_large.sub  # N=400/600, core vs socket mapping        -> results/mpi_placement_large_*.csv
bsub < jobs/mpi_large_base.sub  # N=400/600, one rank (baseline)              -> results/mpi_large_base.csv
bsub < jobs/mpi_large_node.sub  # N=400/600, one node, socket mapping          -> results/mpi_large_node*.csv
bsub < jobs/mpi_large_2n.sub    # N=400/600, two nodes, spread over sockets    -> results/mpi_large_2n*.csv
python3 plotting/plot_decomp_scaling.py        # SVG figures in plots/
PYTHONPATH=plotting python3 plotting/plot_decomp_large.py   # large-N figures
python3 plotting/draw_decompositions.py        # layout / halo figures
```
