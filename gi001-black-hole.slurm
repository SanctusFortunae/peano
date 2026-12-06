#!/bin/bash -l

#SBATCH -J g1bhole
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

# Single black hole integration study (exahype2:integration-test skill, fourth
# study only) on gi001. The black hole needs a Peano build with --with-gsl,
# which the checkout in REPO does not have. Hence this job first builds the
# committed sources (HEAD) in a private copy with GSL, as build-gi001.slurm
# does, and then runs benchmarks/exagrype/single-black-hole/integration-study.py
# from that copy with the end time of tests/integration/run-integration-tests.sh.
# REPO is only read. Submit from a new directory in a data area.

REPO=/cosma/home/dp004/frmh84/peano
WORK=$(pwd -P)
SRC=$WORK/peano-src
END_TIME=0.3      # SINGLE_BLACK_HOLE_END_TIME of run-integration-tests.sh
RUN_TIMEOUT=900   # watchdog of run-integration-tests.sh: SIGTERM after 15 min

case "$WORK/" in
  /cosma/home/*) echo "Do not submit from the home directory" >&2; exit 1 ;;
esac
if [ -e "$SRC" ]; then
  echo "$SRC exists already; submit from a new directory" >&2
  exit 1
fi

module purge
module load cosma/2024 python/3.12.4
module load intel_comp/2025.3.0
module load compiler-rt tbb umf compiler mpi
module load gsl/2.8
module list 2>&1

set -eo pipefail

echo "CPUs allocated: $SLURM_CPUS_ON_NODE, usable by this script: $(nproc)"
which icpx python3 libtoolize aclocal autoconf autoheader automake make
icpx --version
echo "GSL: CPATH=$CPATH LDFLAGS=$LDFLAGS"

mkdir "$SRC"
git -C "$REPO" log -1 --oneline
git -C "$REPO" archive HEAD | tar -x -C "$SRC"
cd "$SRC"

# Run a build step, keeping at most 100 MB of its output in a log file
step() {
  local log=$WORK/$1.log
  shift
  echo "=== $*: start $(date)"
  if ! "$@" 2>&1 | { head -c 100M > "$log"; cat > /dev/null; }; then
    echo "=== failed, last lines of $log:" >&2
    tail -n 200 "$log" >&2
    exit 1
  fi
  echo "=== done $(date)"
}

# Bootstrap as documented in documentation/installation.dox
step libtoolize libtoolize
step aclocal aclocal
step autoconf autoconf
step autoheader autoheader
cp src/config.h.in .
step automake automake --add-missing

# Options of the existing build in REPO plus --with-gsl. The gsl module puts
# its include path into CPATH and its -L/-rpath flags into LDFLAGS.
step configure ./configure CXX=icpx CC=icpx \
  --enable-exahype --enable-blockstructured --enable-loadbalancing \
  --enable-particles --enable-exagrype --with-multithreading=omp --with-gsl \
  CXXFLAGS="-std=c++20 -O3 -qopenmp -Wno-attributes" LDFLAGS="-qopenmp $LDFLAGS"

# At most 64 parallel compile jobs, to limit the memory demand
JOBS=$(nproc)
[ "$JOBS" -gt 64 ] && JOBS=64
step make make -j "$JOBS"
ls -l src/*.a src/exagrype/*.a

set +e

export PYTHONPATH=$SRC/src
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=$SLURM_CPUS_ON_NODE

# Watchdog as in tests/integration/run-integration-tests.sh: SIGTERM (not
# SIGKILL) to any black hole run older than RUN_TIMEOUT seconds
watchdog() {
  while true; do
    for process in /proc/[0-9]*; do
      executable=$(readlink "$process/exe" 2>/dev/null)
      case "$executable" in
        "$WORK"/*/single-black-hole)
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

cd "$WORK"
echo "=== single-black-hole: start $(date), log in $WORK/single-black-hole.log"
python3 -u "$SRC/benchmarks/exagrype/single-black-hole/integration-study.py" \
  --work-directory "$WORK/single-black-hole" --end-time "$END_TIME" 2>&1 \
  | { head -c 200M > "$WORK/single-black-hole.log"; cat > /dev/null; }
status=${PIPESTATUS[0]}
echo "=== single-black-hole: exit code $status, end $(date)"
tail -n 60 "$WORK/single-black-hole.log"
exit $status
