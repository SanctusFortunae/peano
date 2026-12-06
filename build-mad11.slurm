#!/bin/bash -l

#SBATCH -J mdbuild
#SBATCH -o standard_out.%J.out
#SBATCH -e standard_err.%J.err
#SBATCH -p hardwarelab-cpu
#SBATCH -A durham
#SBATCH --nodelist=mad11
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 1:00:00
#SBATCH --mail-user=tobias.weinzierl@durham.ac.uk
#SBATCH --mail-type=ALL
##SBATCH --dependency=afterok:<jobid>

# Compile Peano on mad11 from the committed sources of HEAD of branch exagrype-sbh-studies, default commit
# fc93b6e24 ("Single black hole integration test: never run without load balancing"), in a private copy. The
# checkout in REPO is only read (git archive). Configured with --with-gsl, as
# the single black hole of the integration test needs TwoPunctures. The
# integration test jobs (the mad11 AMR3 test) use the copy in
# $WORK/peano-src. Submit from a new directory in a data area.

REPO=/cosma/home/dp004/frmh84/peano
# Another commit: sbatch --export=ALL,COMMIT=<commit> build-mad11.slurm
COMMIT=${COMMIT:-fc93b6e24}
WORK=$(pwd -P)
SRC=$WORK/peano-src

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

mkdir "$SRC"
git -C "$REPO" log -1 --oneline "$COMMIT"
git -C "$REPO" archive "$COMMIT" | tar -x -C "$SRC"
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

# Options of the build in REPO plus --with-gsl. The gsl module puts its
# include path into CPATH and its -L/-rpath flags into LDFLAGS.
step configure ./configure CXX=icpx CC=icpx \
  --enable-exahype --enable-blockstructured --enable-loadbalancing \
  --enable-particles --enable-exagrype --with-multithreading=omp --with-gsl \
  CXXFLAGS="-std=c++20 -O3 -qopenmp -Wno-attributes" LDFLAGS="-qopenmp $LDFLAGS"

# At most 64 parallel compile jobs, to limit the memory demand
JOBS=$(nproc)
[ "$JOBS" -gt 64 ] && JOBS=64
step make make -j "$JOBS"
ls -l src/*.a src/exagrype/*.a

# Unit tests of the new build (seconds; the AMR branch adds a rotation test).
# A failure is reported but does not fail the job, so the integration test
# jobs, which depend on it with afterok, still run.
set +e
for t in UnitTests2d UnitTests3d; do
  echo "=== $t: start $(date)"
  src/unittests/$t 2>&1 | { head -c 50M > "$WORK/$t.log"; cat > /dev/null; }
  echo "=== $t: exit code ${PIPESTATUS[0]}"
done

echo "Build finished: $SRC"
