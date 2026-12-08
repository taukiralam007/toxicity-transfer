#!/usr/bin/env bash
set -u
cd "$HOME/nhri"
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=0
mkdir -p logs
phase () { local n=$1; shift; echo "=== $n start $(date '+%F %T') ==="
           "$@" > "logs/$n.log" 2>&1; echo "=== $n exit $? $(date '+%F %T') ==="; }

# Representation comparison on mt_dnn alone: ~2.5 h each, not ~37 h.
phase fc_chemberta python3 mt_bench.py --algos mt_dnn --feat chemberta --k 2,10 --seeds 10 --gpu 0
phase fc_mol2vec   python3 mt_bench.py --algos mt_dnn --feat mol2vec   --k 2,10 --seeds 10 --gpu 0
phase fc_analysis  python3 mt_analysis.py

# Then the algorithm arms, which is where the effect sizes come from.
phase algos_k10 python3 mt_bench.py --algos robust_mt_dnn --feat ecfp6 --k 10 --seeds 10 --gpu 0
phase algos_k20 python3 mt_bench.py --algos robust_mt_dnn --feat ecfp6 --k 20 --seeds 10 --gpu 0
phase forest_k10 python3 mt_bench.py --algos mtforestnet --feat ecfp6 --k 10 --max-sets 5 --seeds 10 --gpu 0
phase graph_k10 python3 mt_bench.py --algos mt_dmpnn,mt_gcn,mt_attfp --feat graph --k 10 --max-sets 3 --seeds 10 --gpu 0
phase analysis python3 mt_analysis.py
echo "ALL DONE $(date '+%F %T')"
