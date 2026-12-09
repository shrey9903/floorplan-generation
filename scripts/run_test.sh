#!/bin/bash
# Main experiment: 150 test plans (75 x 8 rooms, 75 x 5-7 rooms), seeds 0-2, one worker on the M2 GPU.
# (A second CPU worker was tried and abandoned: it starved the MPS worker of CPU and slowed it 2.5x.)
# Phase 2 runs the overlap-only ablation on seed 0. Resumable: rerun to continue after a stop.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
COMMON="--split test --steps 10 --lr 0.005 --k 24 --save-masks --device mps --tag _mps"
$PY -W ignore -u scripts/run_methods.py $COMMON --methods hg_single,hg,hg_geo,bok,zs,zs_geo --seeds 0,1,2 >> results/log_mps.txt 2>&1
$PY -W ignore -u scripts/run_methods.py $COMMON --methods zs_ovl --seeds 0 >> results/log_mps.txt 2>&1
echo ALL DONE
