#!/bin/bash

#SBATCH -J g1build
#SBATCH -o standard_out.%J.out
#SBATCH -e standard_err.%J.err
#SBATCH -p hardwarelab-cpu
#SBATCH -A durham
#SBATCH --nodelist=gi001
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 2:00:00
#SBATCH --mail-user=tobias.weinzierl@durham.ac.uk
#SBATCH --mail-type=ALL
##SBATCH --dependency=afterok:<jobid>

# Compile the Peano libraries on gi001 in a private copy of the committed
# sources (HEAD). The checkout in REPO is only read: other jobs use its
# libraries, so it must not be rebuilt. Submit from a directory in a data area.

REPO=/cosma/home/dp004/frmh84/peano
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
module list 2>&1

set -eo pipefail

lscpu | head -n 30
echo "CPUs allocated: $SLURM_CPUS_ON_NODE, usable by this script: $(nproc)"
which icpx python3 libtoolize aclocal autoconf autoheader automake make
icpx --version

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

# Same options as the existing build in REPO
step configure ./configure CXX=icpx CC=icpx \
  --enable-exahype --enable-blockstructured --enable-loadbalancing \
  --enable-particles --enable-exagrype --with-multithreading=omp \
  CXXFLAGS="-std=c++20 -O3 -qopenmp -Wno-attributes" LDFLAGS="-qopenmp"

# At most 64 parallel compile jobs, to limit the memory demand
JOBS=$(nproc)
[ "$JOBS" -gt 64 ] && JOBS=64
step make make -j "$JOBS"

ls -l src/*.a
echo "Build finished: $SRC"
