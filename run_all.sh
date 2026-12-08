#!/usr/bin/env bash
# Queues every remaining arm of the benchmark. Safe to launch any time:
# it waits for an in-flight mt_bench before starting, since two processes
# appending to mt_results.csv can tear a write.
set -u
cd "$HOME/nhri"
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=0
mkdir -p logs

while pgrep -u "$USER" -f "mt_bench.py" | grep -qv "^$$\$"; do
  echo "$(date '+%F %T')  waiting for running mt_bench ..."; sleep 600
done

phase () {
  local name=$1; shift
  echo "=== $name  start $(date '+%F %T') ==="
  "$@" > "logs/$name.log" 2>&1
  echo "=== $name  exit $?  $(date '+%F %T') ==="
}

# 1. Representations. Answers the descriptor comment. k=10 is where the
#    mt_dnn effect resolves, so that is where the comparison is informative.
phase feat_rdkit     python3 mt_bench.py --algos mt_dnn,mtforestnet --feat rdkit     --k 2,10 --seeds 10 --gpu 0
phase feat_chemberta python3 mt_bench.py --algos mt_dnn,mtforestnet --feat chemberta --k 2,10 --seeds 10 --gpu 0

# 2. Size as a manipulated factor. cap 4000 is already done for every
#    algorithm, so this only adds the two smaller caps.
phase size_arm python3 mt_bench.py --algos mt_dnn,robust_mt_dnn,mtforestnet \
    --feat ecfp6 --k 10,20 --caps 500,1500 --seeds 10 --gpu 0

# 3. Finish mt_dnn's tail so the k=100 cells are complete.
phase mtdnn_tail python3 mt_bench.py --algos mt_dnn --feat ecfp6 --k 50,100 --seeds 10 --gpu 0

# 4. Graph arm last: slowest per fit, and the job most likely to crowd
#    others out. Capped at 5 sets per stratum until its cost is known.
phase graph_k10 python3 mt_bench.py --algos mt_dmpnn --feat graph --k 10 --max-sets 5 --seeds 10 --gpu 0
phase graph_k20 python3 mt_bench.py --algos mt_dmpnn --feat graph --k 20 --max-sets 5 --seeds 10 --gpu 0

phase analysis python3 mt_analysis.py
echo "ALL DONE $(date '+%F %T')"
