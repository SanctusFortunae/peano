#!/bin/bash -l

#SBATCH -J g1amrtst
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

# One study of the integration test (exahype2:integration-test skill) on gi001,
# against the build of build-gi001-amr-fixes.slurm. Submit from the directory
# in which that build job ran:
#
#   sbatch gi001-amr-study.slurm <study> <load balancing> [<load balancing>]
#
# with <study> one of point-source, entropy-wave, gauge-wave, single-black-hole.
# tests/integration/run-integration-tests.sh runs all four studies in one go,
# which does not fit into the 6 h limit of the partition. This script hence
# runs one study (or part of it) per job, with the end times, the watchdog and
# the patch file cleanup of that runner, taken from the build's copy.
#
# Finished runs in $WORK/<study> are reused. To split a study, run it first
# with "none", and then with "none spread-out": the second job reuses the
# finished "none" runs, so they stay the references, and it skips the sets
# which have failed with "none", as one job with both would.
#
# The patch files (*.peano-patch-file*) of a study are deleted once the study
# has passed with both load balancings, as run-integration-tests.sh does.

WORK=$(pwd -P)
SRC=$WORK/peano-src
STUDY=$1
shift
LOAD_BALANCINGS="$*"
RUN_TIMEOUT=${RUN_TIMEOUT:-900}

case "$WORK/" in
  /cosma/home/*) echo "Do not submit from the home directory" >&2; exit 1 ;;
esac
if [ ! -f "$SRC/src/libTarch.a" ]; then
  echo "No Peano build in $SRC" >&2
  exit 1
fi
if [ -z "$LOAD_BALANCINGS" ]; then
  echo "usage: sbatch $0 <study> <load balancing> [<load balancing>]" >&2
  exit 1
fi

module purge
module load cosma/2024 python/3.12.4
module load intel_comp/2025.3.0
module load compiler-rt tbb umf compiler mpi
module load gsl/2.8
module list 2>&1

export OMP_NUM_THREADS=$SLURM_CPUS_ON_NODE
# No OMP_PLACES/OMP_PROC_BIND: studies may run several executables at once.
export PYTHONPATH=$SRC/src
export PYTHONUNBUFFERED=1

which icpx python3 || exit 1
echo "CPUs allocated by Slurm: $SLURM_CPUS_ON_NODE"

# End times of the runner of the build
eval "$(grep -E '^[A-Z_]+_END_TIME=[0-9.]+$' "$SRC/tests/integration/run-integration-tests.sh")"
case "$STUDY" in
  point-source)
    ARGS=("$SRC/benchmarks/exahype2/euler/point-source/amr-study.py"
          --end-time "$POINT_SOURCE_END_TIME") ;;
  entropy-wave)
    ARGS=("$SRC/benchmarks/exahype2/euler/smooth-convergence-test/convergence-study.py"
          --end-time "$ENTROPY_WAVE_END_TIME") ;;
  gauge-wave)
    ARGS=("$SRC/benchmarks/exagrype/gauge-wave/convergence-study.py"
          --end-time "$GAUGE_WAVE_END_TIME" --output-directory "$WORK/gauge-wave/out") ;;
  single-black-hole)
    # its end times depend on the AMR levels, see integration-study.py
    ARGS=("$SRC/benchmarks/exagrype/single-black-hole/integration-study.py") ;;
  *) echo "unknown study $STUDY" >&2; exit 1 ;;
esac

# Watchdog of run-integration-tests.sh: SIGTERM (not SIGKILL) to any simulation
# in the work directory which runs longer than RUN_TIMEOUT seconds
watchdog() {
  while true; do
    for process in /proc/[0-9]*; do
      executable=$(readlink "$process/exe" 2>/dev/null)
      case "$executable" in
        "$WORK"/*/gauge-wave | "$WORK"/*/smooth-convergence-test | "$WORK"/*/point-source | "$WORK"/*/single-black-hole)
          pid=${process#/proc/}
          age=$(ps -o etimes= -p "$pid" | tr -d ' ')
          if [ -n "$age" ] && [ "$age" -gt "$RUN_TIMEOUT" ]; then
            echo "$(date +%T) SIGTERM after ${age}s: $executable" >>"$WORK/watchdog.log"
            kill "$pid"
          fi
          ;;
      esac
    done
    sleep 30
  done
}
watchdog &
trap "kill $! 2>/dev/null" EXIT

LOG=$WORK/$STUDY-$SLURM_JOB_ID.log
echo "=== $STUDY ($LOAD_BALANCINGS): start $(date), log in $LOG"
python3 -u "${ARGS[@]}" --work-directory "$WORK/$STUDY" \
  --load-balancing $LOAD_BALANCINGS 2>&1 \
  | { head -c 200M > "$LOG"; cat > /dev/null; }
status=${PIPESTATUS[0]}
echo "=== $STUDY ($LOAD_BALANCINGS): exit code $status, end $(date)"
tail -n 80 "$LOG"

# Patch file cleanup of run-integration-tests.sh, once the whole study passed
if [ "$status" -eq 0 ] && [ "$LOAD_BALANCINGS" = "none spread-out" ]; then
  directory=$WORK/$STUDY
  count=$(find "$directory" -type f -name '*.peano-patch-file*' | wc -l)
  find "$directory" -type f -name '*.peano-patch-file*' -delete
  echo "$(date +%T) deleted $count patch file(s) in $directory"
fi
exit $status
