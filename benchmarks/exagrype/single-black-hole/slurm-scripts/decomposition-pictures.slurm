#!/bin/bash -l
#SBATCH -J sbhdecom
#SBATCH -o decomposition-pictures.%J.out
#SBATCH -e decomposition-pictures.%J.err
#SBATCH -p hardwarelab-cpu
#SBATCH -A durham
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH -t 1:00:00
#SBATCH --mail-user=tobias.weinzierl@durham.ac.uk
#SBATCH --mail-type=ALL
##SBATCH --dependency=afterok:<jobid>

# Pictures of the best-case domain decomposition of each partitioning strategy of
# the offline load balancing for the single black hole with 0, 1 and 2 AMR levels.
#
# "Best case" is the number of trees with the shortest summed time of the 11 time
# step sweeps in the study of 7 Dec 2026 (fv, fusion compiler, 224 threads on gi001,
# the hardcoded load balancing decomposing the stored mesh, i.e. --mesh-file;
# runs-mesh/results.csv in /cosma/apps/dp004/frmh84/tmp/sbh-lb-12h). Single runs: the
# differences between the strategies at the optimum are of the order of the noise.
#
# The script plans the decomposition of each stored mesh (no build, no run of the
# benchmark) with inspect-decomposition.py, i.e. with the Python API
# toolbox.loadbalancing.api, and writes
#   <mesh>-<strategy>-<trees>trees.png and .pdf
# (toolbox.loadbalancing.api.visualize.DecompositionVisualizer) into the
# directory meshes next to single-black-hole.py: three slices through the centre of
# the domain and the number of leaf cells per tree.
#
# The mesh files are the snapshots which single-black-hole.py writes with --plot-mesh
# for the settings of the study (domain size 172, volume size 1.2, patch size 6,
# AMR radius 2, initial data flat, as the mesh does not depend on the data):
#   single-black-hole.py --scheme fv --variant profile --domain-size 172.0 \
#     --volume-size 1.2 --patch-size 6 --amr-levels <N> --amr-radius 2.0 \
#     --end-time 0.001 --plot-interval 0 --checkpoint-interval 0 --plot-mesh \
#     --initial-data flat --load-balancing none
# renamed to mesh-AMR<N>-CCZ4.peano-patch-file (the index file includes its data file by
# absolute path). The mesh of two AMR levels needs the GridPatchFileReader fix
# "round the level of a patch size instead of truncating".
#
# Submit from a directory in a data area (not from the home directory) so that the
# logs do not land there:
#   cd /cosma/apps/dp004/frmh84/tmp/sbh-decomposition-pictures && \
#   sbatch /path/to/decomposition-pictures.slurm
#
# Environment (defaults in brackets):
#   REPO    Peano checkout with this script [the worktree of the branch worktree-decomp-pictures]
#   MESHES  Directory with mesh-AMR<N>-CCZ4.peano-patch-file [/cosma/apps/dp004/frmh84/tmp/sbh-lb-12h/meshes]

REPO=${REPO:-/cosma/home/dp004/frmh84/peano/.claude/worktrees/fix-mesh-reader-level}
MESHES=${MESHES:-/cosma/apps/dp004/frmh84/tmp/sbh-lb-12h/meshes}
OUT=$REPO/benchmarks/exagrype/single-black-hole/meshes
SCRIPT=$REPO/benchmarks/exagrype/single-black-hole/inspect-decomposition.py

case "$(pwd -P)/" in
  /cosma/home/*) echo "Do not submit from the home directory" >&2; exit 1 ;;
esac

module purge
module load cosma/2024 python/3.12.4
module list 2>&1

set -o pipefail
export PYTHONPATH=$REPO/src:$REPO/python
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1

# Best number of trees per AMR level and strategy (7 Dec 2026, summed step time in s)
# AMR level, strategy, trees
CASES="
0 equidistant 9
0 quantised 14
0 multiscale 9
0 quantised+multiscale 9
0 chains 9
0 quantised+chains 14
1 equidistant 7
1 quantised 7
1 multiscale 14
1 quantised+multiscale 14
1 chains 7
1 quantised+chains 7
2 equidistant 7
2 quantised 7
2 multiscale 7
2 quantised+multiscale 7
2 chains 7
2 quantised+chains 14
"

mkdir -p "$OUT"
failed=0
while read -r amr strategy trees; do
  [ -z "$amr" ] && continue
  mesh=$MESHES/mesh-AMR$amr-CCZ4.peano-patch-file
  echo "=== $(date +%T) AMR $amr, $strategy, $trees trees"
  python3 -u "$SCRIPT" "$mesh" --trees "$trees" --strategy "$strategy" \
    --verbosity visualisation --output-directory "$OUT" 2>&1 | tail -n 200 || failed=1
done <<<"$CASES"

ls -l "$OUT"/mesh-AMR*-CCZ4-*trees.png "$OUT"/mesh-AMR*-CCZ4-*trees.pdf 2>&1 | tail -n 100
echo "=== done $(date +%T), failed=$failed"
exit $failed
