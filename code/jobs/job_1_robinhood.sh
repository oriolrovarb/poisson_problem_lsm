#!/bin/bash
#BSUB -J prof_robinhood
#BSUB -q hpcintro
#BSUB -W 1:00
#BSUB -M 4GB
#BSUB -n 16
#BSUB -R "span[hosts=1]"
#BSUB -R "affinity[core(1):distribute=balance]"
#BSUB -o jobs/output/prof_robinhood_%J.out
#BSUB -e jobs/output/prof_robinhood_%J.err

module load matplotlib/3.10.3-numpy-2.3.1-python-3.12.11 >& /dev/null
module load mpi4py/4.0.3-python-3.12.11-openmpi-5.0.8 >& /dev/null
module load mpiP

export OMPI_MCA_rmaps_base_mapping_policy="socket"
export OMPI_MCA_hwloc_base_binding_policy="core"
export OMPI_MCA_hwloc_base_report_bindings=1

N=1000
mkdir -p results/mpiP_robinhood_${N} jobs/output
ITER=10
rm -f results/topo_robinhood.csv results/topo_robinhood_ranks.csv

export MPIP="-d -f results/mpiP_robinhood_${N}"
mpiPrun -n 16 python3 main_mpi.py -N $N --max-iter $ITER --tol 0 \
    --csv results/topo_robinhood_${N}.csv --rank-csv results/topo_robinhood_ranks_${N}.csv