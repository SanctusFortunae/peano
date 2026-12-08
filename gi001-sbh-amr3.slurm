#!/bin/bash -l

#SBATCH -J g1sbhamr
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

# Single black hole integration study (exahype2:integration-test skill) on
# gi001, with three AMR levels only and with the load balancing spread-out
# (the study's default now), for one scheme. Uses the build in $WORK/peano-src
# of build-gi001-amr-fixes.slurm. Submit from the directory of that build:
#
#   sbatch -J g1sbh3fv  gi001-sbh-amr3.slurm fv
#   sbatch -J g1sbh3rk  gi001-sbh-amr3.slurm rk4fd4
#
# The reference of a scheme and AMR level is its first successful run, i.e.
# splitting by scheme keeps every reference. A run which takes longer than
# RUN_TIMEOUT seconds (default 2700, i.e. 45 min) gets SIGTERM from the
# watchdog below. The 15 min of run-integration-tests.sh were too short for
# three AMR levels: on 5/6 Dec, fv needed some 13-17 min and rk4fd4 more than
# 15 min (it had reached t=0.18 of 0.3 after 13 min).
#
# The patch files (*.peano-patch-file*) are deleted once the study has passed,
# as run-integration-tests.sh does. Finished runs in $WORK/single-black-hole-amr3
# are reused.

WORK=$(pwd -P)
SRC=$WORK/peano-src
SCHEME=$1
RUN_TIMEOUT=${RUN_TIMEOUT:-2700}

case "$WORK/" in
  /cosma/home/*) echo "Do not submit from the home directory" >&2; exit 1 ;;
esac
if [ ! -f "$SRC/src/libTarch.a" ]; then
  echo "No Peano build in $SRC" >&2
  exit 1
fi
case "$SCHEME" in
  fv | rk4fd4) ;;
  *) echo "usage: sbatch $0 fv|rk4fd4" >&2; exit 1 ;;
esac

module purge
module load cosma/2024 python/3.12.4
module load intel_comp/2025.3.0
module load compiler-rt tbb umf compiler mpi
module load gsl/2.8
module list 2>&1

export OMP_NUM_THREADS=$SLURM_CPUS_ON_NODE
export PYTHONPATH=$SRC/src
export PYTHONUNBUFFERED=1
which icpx python3 || exit 1
echo "CPUs allocated by Slurm: $SLURM_CPUS_ON_NODE"

# Watchdog of run-integration-tests.sh: SIGTERM (not SIGKILL) to a black hole
# run older than RUN_TIMEOUT seconds
watchdog() {
  while true; do
    for process in /proc/[0-9]*; do
      executable=$(readlink "$process/exe" 2>/dev/null)
      case "$executable" in
        "$WORK"/*/single-black-hole)
          pid=${process#/proc/}
          age=$(ps -o etimes= -p "$pid" | tr -d ' ')
          if [ -n "$age" ] && [ "$age" -gt "$RUN_TIMEOUT" ]; then
            echo "$(date +%T) SIGTERM after ${age}s: $executable" >>"$WORK/watchdog-$SLURM_JOB_ID.log"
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

LOG=$WORK/single-black-hole-amr3-$SCHEME-$SLURM_JOB_ID.log
echo "=== single-black-hole $SCHEME amr-3: start $(date), log in $LOG"
python3 -u "$SRC/benchmarks/exagrype/single-black-hole/integration-study.py" \
  --work-directory "$WORK/single-black-hole-amr3" \
  --schemes "$SCHEME" --amr-levels 3 --load-balancing spread-out 2>&1 \
  | { head -c 200M > "$LOG"; cat > /dev/null; }
status=${PIPESTATUS[0]}
echo "=== single-black-hole $SCHEME amr-3: exit code $status, end $(date)"
tail -n 60 "$LOG"

if [ "$status" -eq 0 ]; then
  count=$(find "$WORK/single-black-hole-amr3" -type f -name '*.peano-patch-file*' | wc -l)
  find "$WORK/single-black-hole-amr3" -type f -name '*.peano-patch-file*' -delete
  echo "$(date +%T) deleted $count patch file(s)"
fi
exit $status
