#!/bin/bash
#BSUB -J nonblock_p16
#BSUB -q hpcintro
#BSUB -W 1:00
#BSUB -M 4GB
#BSUB -n 16
#BSUB -R "span[ptile=8]"
#BSUB -o jobs/output/nonblock_p16_%J.out
#BSUB -e jobs/output/nonblock_p16_%J.err

module load matplotlib/3.10.3-numpy-2.3.1-python-3.12.11 >& /dev/null
module load mpi4py/4.0.3-python-3.12.11-openmpi-5.0.8 >& /dev/null

NP=16
ITER=10
SIZES="100 200 400 600 800 1000"
OUT_DIR="results_new"
MOPTS="--report-bindings --bind-to core --map-by node"

mkdir -p jobs/output "$OUT_DIR"

CSV_BLOCK="${OUT_DIR}/blocking_p16.csv"
CSV_NONBLOCK="${OUT_DIR}/nonblock_p16.csv"
CSV_OVERLAP="${OUT_DIR}/overlap_p16.csv"

rm -f "$CSV_BLOCK" "$CSV_NONBLOCK" "$CSV_OVERLAP" \
      "${OUT_DIR}/blocking_ranks_p16.csv" \
      "${OUT_DIR}/nonblock_ranks_p16.csv" \
      "${OUT_DIR}/overlap_ranks_p16.csv"

for N in $SIZES; do
    # Blocking MPI baseline
    mpirun -np $NP $MOPTS python3 main_mpi.py \
        -N $N --max-iter $ITER --tol 0 \
        --csv "$CSV_BLOCK" --rank-csv "${OUT_DIR}/blocking_ranks_p16.csv"

    # Non-blocking MPI without overlap
    mpirun -np $NP $MOPTS python3 mpi_nonblocking.py \
        -N $N --max-iter $ITER --tol 0 \
        --csv "$CSV_NONBLOCK" --rank-csv "${OUT_DIR}/nonblock_ranks_p16.csv"

    # Non-blocking MPI with overlap
    mpirun -np $NP $MOPTS python3 mpi_nonblocking_improved.py \
        -N $N --max-iter $ITER --tol 0 \
        --csv "$CSV_OVERLAP" --rank-csv "${OUT_DIR}/overlap_ranks_p16.csv"
done