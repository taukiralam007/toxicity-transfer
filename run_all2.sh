#!/usr/bin/env bash
# Representation benchmark first (the professor's "in addition" item),
# then the remaining algorithm arms. Every phase resumes, so nothing
# already in mt_results.csv is recomputed.
set -u
cd "$HOME/nhri"
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=0
mkdir -p logs

phase () {
  local name=$1; shift
  echo "=== $name  start $(date '+%F %T') ==="
  "$@" > "logs/$name.log" 2>&1
  echo "=== $name  exit $?  $(date '+%F %T') ==="
}

# --- the additional work: four representations, head to head ---
# k=2 and k=10: k=10 is where the ecfp6 effect resolved, so that is where
# a representation difference is informative. Vector-input models only --
# the graph models learn their own representation and cannot take these.
phase feat_rdkit     python3 mt_bench.py --algos mt_dnn,mtforestnet --feat rdkit     --k 2,10 --seeds 10 --gpu 0
phase feat_chemberta python3 mt_bench.py --algos mt_dnn,mtforestnet --feat chemberta --k 2,10 --seeds 10 --gpu 0
phase feat_mol2vec   python3 mt_bench.py --algos mt_dnn,mtforestnet --feat mol2vec   --k 2,10 --seeds 10 --gpu 0
phase analysis_feat  python3 mt_analysis.py

# --- then back to the algorithm arms ---
phase algos_k10 python3 mt_bench.py --algos robust_mt_dnn,mtforestnet --feat ecfp6 --k 10 --seeds 10 --gpu 0
phase algos_k20 python3 mt_bench.py --algos robust_mt_dnn,mtforestnet --feat ecfp6 --k 20 --seeds 10 --gpu 0
phase size_arm  python3 mt_bench.py --algos mt_dnn,robust_mt_dnn,mtforestnet --feat ecfp6 --k 10,20 --caps 500,1500 --seeds 10 --gpu 0
phase mtdnn_tail python3 mt_bench.py --algos mt_dnn --feat ecfp6 --k 50,100 --seeds 10 --gpu 0
phase graph_k10 python3 mt_bench.py --algos mt_dmpnn --feat graph --k 10 --max-sets 5 --seeds 10 --gpu 0
phase graph_k20 python3 mt_bench.py --algos mt_dmpnn --feat graph --k 20 --max-sets 5 --seeds 10 --gpu 0

phase analysis python3 mt_analysis.py
echo "ALL DONE $(date '+%F %T')"
