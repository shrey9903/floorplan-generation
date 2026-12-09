# Run log

All runs on one Apple M2 laptop (8 GB), PyTorch 2.15, MPS backend, November 2026.
Noise for (plan p, seed s, draw k) uses seed 1000p + 100s + k, so every run can be repeated exactly.

| # | Date | Split / plans | Command | Purpose | Outcome |
|---|---|---|---|---|---|
| 1 | Nov 22 | — | `python scripts/validate_converter.py` | RPLAN converter vs. 6 official House-GAN++ graphs | 6/6 identical (room types, door counts, door connections) |
| 2 | Nov 22 | 10 graphs | `python tests/test_equivalence.py` | Differentiable inference vs. official `test.py` loop | max abs diff 0 |
| 3 | Nov 22 | dev, 8 plans | search-design checks (last pass only vs. all passes) | Choose which noise to search, step size, steps | last pass only: loss 0.272 -> 0.271; all passes, lr 0.005, 10 steps: 0.272 -> 0.090; < 50 % of Adam steps lower the loss -> keep best iterate |
| 4 | Nov 22-23 | dev, planned 40 plans (--limit 40), seed 0; stopped after 6 complete plans + 1 partial | `run_methods.py --split dev --limit 40 ...` (`results/dev.csv`, `results/dev_log.txt`) | Sanity check of all methods and timing | stopped by me (exit code 144) to free compute for the test run; not used for any reported number |
| 5 | Nov 23 | test, 400+400 plans | two workers (MPS + CPU) | First test attempt | stopped by me (exit code 144): CPU worker slowed MPS worker ~2.5x (3.3 -> 8.5 min/plan); outputs deleted |
| 6 | Nov 23-24 | test, 150 plans (75 x 8 rooms, 75 x 5-7 rooms), seeds 0-2 | `caffeinate -i bash scripts/run_test.sh` (phase 1: hg_single, hg, hg_geo, bok, zs, zs_geo) | Main experiment | 2,700 layouts; resumed after interruptions (resumable CSV) |
| 7 | Nov 24 | test, 150 plans, seed 0 | `scripts/run_test.sh` phase 2 (zs_ovl) | Loss ablation | 150 layouts; finished 07:59 Nov 24 |
| 8 | Nov 24 | — | `merge_results.py`, `analyze.py --split test`, `failure_modes.py`, `make_tables.py`, `make_figures.py` | All reported numbers | `results/summary_test.csv`, `results/analyze_test.txt`, `results/failure_modes_test.csv` |

Settings fixed on dev before the test run: K = 24, Adam lr 0.005, 10 steps, all 11 passes searched,
loss weights (adjacency 1, door 0.5, min area 12 px, prior 1e-3, sharpness 4).

Generator time on the test run (sum of per-layout times in `results/test.csv`):
best-of-K 3.44 h, noise search 3.41 h, ablation 0.85 h, baselines 0.30 h, about 8.0 h in total
(the `zs_geo` rows reuse the `zs` layouts and their time is not counted again).
Median per layout: baseline 1.1 s, best-of-K 25.3 s, noise search 21.9 s.
