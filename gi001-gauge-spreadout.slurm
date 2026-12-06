#!/bin/bash

#SBATCH -J g1gwsprd
#SBATCH -o standard_out.%J.out
#SBATCH -e standard_err.%J.err
#SBATCH -p hardwarelab-cpu
#SBATCH -A durham
#SBATCH --nodelist=gi001
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 6:00:00
#SBATCH --mail-user=tobias.weinzierl@durham.ac.uk
#SBATCH --mail-type=ALL
##SBATCH --dependency=afterok:<jobid>

# Peano integration test on gi001, study: gauge-wave, load balancing: spread-out.
# Uses the source copy built by build-gi001.slurm. Submit from a directory of
# its own in a data area. Finished runs in that directory are reused.

module purge
module load cosma/2024 python/3.12.4
module load intel_comp/2025.3.0
module load compiler-rt tbb umf compiler mpi

export OMP_NUM_THREADS=$SLURM_CPUS_ON_NODE
# No OMP_PLACES/OMP_PROC_BIND: studies may run several executables at once.

REPO=/cosma/apps/dp004/frmh84/tmp/peano-gi001/peano-src
export PYTHONPATH=$REPO/src
export PYTHONUNBUFFERED=1
WORK=$(pwd -P)

case "$WORK/" in
  /cosma/home/*) echo "Do not submit from the home directory" >&2; exit 1 ;;
esac
if [ ! -f "$REPO/src/libTarch.a" ]; then
  echo "No Peano build in $REPO" >&2
  exit 1
fi
which icpx python3 || exit 1
icpx --version
echo "CPUs allocated by Slurm: $SLURM_CPUS_ON_NODE"
# CPUs this script may run on (nproc would just report OMP_NUM_THREADS)
taskset -pc $$

# Cap stderr at 50 MB while still draining the pipe
exec 2> >({ head -c 50M; cat >/dev/null; } >&2)

RESULT=0
declare -a SUMMARY
for LB in spread-out; do
  echo "=== gauge-wave $LB: start $(date)"
  python3 "$REPO/benchmarks/exagrype/gauge-wave/convergence-study.py" \
    --work-directory "$WORK/runs" --output-directory "$WORK/out" \
    --cores "$SLURM_CPUS_ON_NODE" --load-balancing "$LB"
  status=$?
  echo "=== gauge-wave $LB: exit code $status, end $(date)"
  SUMMARY+=("gauge-wave $LB: exit code $status")
  [ $status -ne 0 ] && RESULT=1
done

echo "=== Summary"
printf '%s\n' "${SUMMARY[@]}"
exit $RESULT
