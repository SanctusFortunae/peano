#!/bin/bash

#SBATCH -J g1test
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

# Peano/ExaHyPE 2 integration test on gi001: all three studies, all load
# balancings and task graph compilers. Uses the source copy built by
# build-gi001.slurm. Submit from a new directory in a data area; all runs and
# outputs go there. Finished runs in that directory are reused.

module purge
module load cosma/2024 python/3.12.4
module load intel_comp/2025.3.0
module load compiler-rt tbb umf compiler mpi

export OMP_NUM_THREADS=$SLURM_CPUS_ON_NODE
# No OMP_PLACES/OMP_PROC_BIND: the gauge wave study runs several executables at
# the same time, and close binding would pin all of them to the same first cores.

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
echo "CPUs allocated: $SLURM_CPUS_ON_NODE, usable by this script: $(nproc)"

# Cap stderr at 50 MB while still draining the pipe
exec 2> >({ head -c 50M; cat >/dev/null; } >&2)

declare -a SUMMARY
run_study() {
  local label=$1
  shift
  echo "=== $label: start $(date)"
  python3 "$@"
  local status=$?
  echo "=== $label: exit code $status, end $(date)"
  SUMMARY+=("$label: exit code $status")
}

# One tree first; within each load balancing, the short studies come first so
# that their verdicts exist even if the job hits the time limit.
for LB in none spread-out; do
  run_study "point-source $LB" \
    "$REPO/benchmarks/exahype2/euler/point-source/amr-study.py" \
    --work-directory "$WORK/point-source" --load-balancing "$LB"
  run_study "entropy-wave $LB" \
    "$REPO/benchmarks/exahype2/euler/smooth-convergence-test/convergence-study.py" \
    --work-directory "$WORK/entropy-wave" --load-balancing "$LB"
  run_study "gauge-wave $LB" \
    "$REPO/benchmarks/exagrype/gauge-wave/convergence-study.py" \
    --work-directory "$WORK/gauge-wave" \
    --output-directory "$WORK/gauge-wave/out-$LB" \
    --cores "$SLURM_CPUS_ON_NODE" --load-balancing "$LB"
done

echo "=== Summary"
printf '%s\n' "${SUMMARY[@]}"
