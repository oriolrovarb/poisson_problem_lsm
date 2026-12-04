# Code for 02616 Project 2: 3D Poisson with MPI and Numba

All code used for the report. Run everything from this folder on the DTU HPC:

```shell
module load matplotlib/3.10.3-numpy-2.3.1-python-3.12.11
module load mpi4py/4.0.3-python-3.12.11-openmpi-5.0.8
python3 -m pip install --user numba            # only for the Numba / hybrid runs
```

Batch jobs: `bsub < jobs/<name>.sub` (or `.sh`). They write CSV files to `results/`
and logs to `jobs/output/`. Plot scripts read `results/` and write SVG files to `plots/`.

## Solvers

| File | What |
|------|------|
| `main_sequential.py` | Sequential solver, NumPy kernel or Numba kernel (`--numba --threads T`) |
| `main_mpi.py` | MPI, 1D slab decomposition, blocking `Sendrecv` |
| `mpi_nonblocking.py` | MPI, non-blocking `Isend`/`Irecv`, no overlap |
| `mpi_nonblocking_improved.py` | MPI, non-blocking with overlap of communication and computation |
| `main_mpi_cart.py` | MPI on a 3D Cartesian grid (`--dims Px Py Pz`: slab, pencil, cube); with `--numba --threads T` the hybrid MPI + Numba version |
| `poisson/` | Shared modules: arguments, grid, problem, NumPy kernels (`jacobi.py`), Numba kernels (`jacobi_numba.py`), decomposition and halo exchange, metrics, output |
| `jacobi_poisson.py` | First single-file version of the solver |
| `tests/check_correctness.py` | Compares all parallel runs with the sequential solver |
| `benchmarks/stream.c` | STREAM memory bandwidth benchmark |

Quick check: `python3 main_sequential.py -N 30` gives 680 iterations and max error 3.42e-03.
Run `python3 main_sequential.py -h` for all options.

## Report section → jobs and plots

| Section | Jobs | Plot scripts |
|---------|------|--------------|
| 2 Sequential baseline | `baseline.sub` | `plot_baseline.py` |
| 3 MPI, strong scaling | `mpi_strong.sub` | `plot_scaling.py`, `plot_load_balance.py` |
| 3.1 Placement | `mpi_profiling.sh`, `job_1_robinhood.sh`, `job_2_balanced.sh`, `job_6_ptile` (mpiP) | |
| 4 Non-blocking | `mpi_nonblock.sh`, `mpi_nonblock_improved.sh`, `compare_blocknonblock16.sh` | |
| 5 Hybrid MPI + Numba | `size_test_numba.sub`, `warmup.sub`, `hybrid.sub`, `hybrid_n800.sub` | `plot_warmup.py`, `plot_warmup_vs_n.py`, `plot_hybrid.py results/hybrid_n800.csv` |
| 6 Domain decomposition | `mpi_decomp.sub`, `mpi_multinode.sub`, `mpi_placement.sub`, `mpi_placement_large.sub`, `mpi_large_base.sub`, `mpi_large_node.sub`, `mpi_large_2n.sub`, `mpi_socket2n.sub` | `draw_decompositions.py`, `plot_decomp_scaling.py`, `plot_decomp_large.py` |
| 6.3 Correctness | `correctness.sub` | `tests/check_correctness.py` |
| Memory bandwidth | `stream.sub` | `plot_bandwidth.py` |
| Problem sizes (all sections) | `size_test.sub` | `plot_problem_size.py` |
