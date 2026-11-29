# MovieLens 1M Recommender System — Team 9

Course project for Recommender Systems (TAU) on MovieLens 1M, in three parts:

1. **Part 1:** data characterisation, temporal split, most-popular and item-kNN baselines.
2. **Part 2:** four additional models, equal-budget tuning, paired significance tests,
   disaggregated results and a sparsity ablation.
3. **Part 3 (Track A):** MMR re-ranking for diversity, and its effect on popularity bias.

The full method, justifications and analysis are in the report
(`reports/Recommender_Systems_Report_Group_9.docx`). This README covers how to reproduce it.

## Setup

**Data.** Download `ml-1m.zip` from the [MovieLens 1M page](https://grouplens.org/datasets/movielens/1m/)
and extract `movies.dat`, `ratings.dat` and `users.dat` into a folder (default: `data/`).
The raw files are not committed; see the dataset's README for its usage terms.

**Environment.** Python 3.14, with the pinned versions in `requirements.txt`:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Reproduce all results

```bash
python run_all.py --data-dir ./data
```

This regenerates every number and figure in the report (Parts 1–3). Options:

| Option | Effect |
|---|---|
| `--data-dir PATH` | folder containing the three `.dat` files (default `data/`) |
| `--part {1,2,3,all}` | run a single part (default `all` |
| `--output-dir PATH` | where results are written (default `results/`) |
| `--show-plots` | also open the Part 1 figures interactively |

All randomness uses **seed 42** (`src/config.py`): bootstrap and sign-flip tests,
the sparsity subsamples and Multi-VAE training. Run the unit tests with
`python -m unittest discover -s tests -v`.

## Repository layout

```text
run_all.py              single entry point (calls run_part2.py and run_part3.py)
src/
  config.py             shared constants: seed, split quantiles, VAE and Part 3 settings
  preprocessing.py      loading and the global temporal 80/10/10 split
  analysis.py           Part 1 data characterisation and plots
  baselines.py          most-popular variants and item-kNN (Part 1)
  evaluation.py         Precision/Recall/NDCG@10 and catalogue coverage
  models.py             User-kNN, ContentProfile, Hybrid, Multi-VAE
  part2_evaluation.py   per-user metrics, bootstrap intervals, sign-flip test
  part3_diversity.py    MMR re-ranker, ILD, Gini, calibration error
tests/                  hand-checkable tests for Parts 2 and 3
results/                generated outputs (see below)
reports/                cumulative report (.docx) and results workbook (.xlsm)
```

## Protocol (all parts)

- **Split:** global temporal cut at the 80% and 90% timestamp quantiles
  (800,164 / 100,024 / 100,021 ratings). No users or items are filtered.
- **Relevance:** rating ≥ 4. Models rank all 3,883 movies minus everything the user
  rated in training; no negative sampling.
- **Cohorts:** the main cohort is users with at least one positive training rating and
  one relevant held-out movie (492 validation, 991 test). All 1,188 test users are
  reported as well.
- **Selection:** settings chosen by validation NDCG@10; test is evaluated once afterwards,
  without refitting on validation.

## Part 2 — models

| Model | Paradigm | Validation grid (8 settings each) | Selected |
|---|---|---|---|
| Item-kNN (baseline) | Neighbourhood CF | k ∈ {10, 20, 40, 80} × {Cosine, Jaccard} | k=80, Cosine |
| User-kNN | Neighbourhood CF | k ∈ {10, 20, 40, 80, 120, 160, 200, 300} | k=160 |
| ContentProfile | Content-based | year_weight ∈ {0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9} | 0 (genre only) |
| Hybrid | Hybrid | alpha ∈ {0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.95} | 0.95 |
| Multi-VAE | Neural | lr ∈ {1e-4, 1e-3} × KL cap ∈ {0.2, 0.3} × hidden ∈ {300, 600} | 1e-4, 0.3, 300 |

- **Self-implemented core algorithm: `ContentProfile`** (`src/models.py`, Lecture 2.2,
  slides 4–7), built directly in NumPy. User-kNN, Hybrid and Multi-VAE are also our own
  implementations. The Multi-VAE uses PyTorch only for layers, gradients and the optimiser.
- The Hybrid blends User-kNN (k=40) and ContentProfile (year_weight=0.25), both fixed in
  advance, so only alpha is tuned and it gets the same budget as the other models.
- **Uncertainty:** 95% user-bootstrap intervals (2,000 resamples) and paired two-sided
  sign-flip tests (10,000 randomisations) against item-kNN, Holm-corrected over
  18 comparisons (6 models × 3 training sizes).
- **Breakdowns:** user activity (≤ 86 vs > 86 training ratings) and early vs late test
  period (split at the median test timestamp, 993074159).
- **Sparsity ablation:** nested uniform subsamples of 100%, 50% and 20% of the training
  rows, refitted with the full-data settings (no retuning), with the test cohort fixed.

## Part 3 — Track A: MMR re-ranking

- **Base model:** User-kNN (k=160), which had the highest test NDCG@10 in Part 2 (0.2196).
  On validation, Multi-VAE was higher (0.150 vs 0.143). The three collaborative models'
  test differences all fall within their confidence intervals.
- **Intervention:** MMR (Lecture 5.1, slide 9) over the base model's top-100 unseen
  movies, with scores scaled so the best candidate = 1. λ = 1 reproduces the base list exactly.
- **Item distance:** Jaccard distance between binary 18-genre vectors,
  `1 − |shared genres| / |union of genres|`, used both in MMR and for intra-list diversity.
- **Sweep:** λ ∈ {1, 0.95, 0.9, 0.8, …, 0.1, 0} on validation and test. The operating point
  uses a rule fixed in advance: the lowest λ that keeps ≥ 95% of the base validation
  NDCG@10. This selects **λ = 0.8**.
- **Metrics:** Precision/Recall/NDCG@10, intra-list diversity, catalogue coverage, Gini,
  and calibration error (Steck's KL, smoothing 0.01). We also report long-tail share:
  list slots outside the 315 movies that hold half of the positive training ratings.
- **Headline (test):** at λ = 0.8, ILD rises from 0.783 to 0.837 and calibration error falls
  from 0.876 to 0.717. The NDCG change is +0.0012 (95% CI −0.0019 to 0.0043).
  Long-tail share stays about 1% and Gini about 0.98: genre diversity does not reduce popularity bias.

## Outputs

| Path | Contents |
|---|---|
| `results/test_results.csv`, `validation_results.csv`, `knn_tuning.csv`, `plots/` | Part 1 (plus `vae_history.csv`, the Multi-VAE training curve) |
| `results/part2/models.csv`, `disaggregated.csv`, `sparsity.csv` | Part 2 results in the course template schema |
| `results/part2/tuning.csv`, `selected_settings.json`, `paired_differences.csv`, `per_user_metrics.csv` | Part 2 audit files |
| `results/part3/diversity.csv` | Part 3 results in the template schema (test, one row per λ) |
| `results/part3/sweep.csv`, `paired_differences.csv`, `breakdown.csv`, `example_user.csv`, `frontier.png` | Part 3 analysis and figure |
| `results/*/run_metadata.json` | seed, settings, Python version and data-file SHA-256 hashes |

## Team

- Irfan Khan (153218338), GitHub: Irfankhanai
- Kaan Pide (152267623), GitHub: klsaerf
- Reinis Gustavs Ignatjevs (152215565), GitHub: ExtraAngel

Report: <https://1drv.ms/w/c/177f4cc807f3bf5e/IQD5x2IMgCwRRI5CtYQvwgJfASXGNfXRLlU4diSGVNa_t_Q?e=38vRHh>  
Results workbook: <https://1drv.ms/x/c/177f4cc807f3bf5e/IQATyvUshz6gQ6-Ho7eYhV1xAZfoiG5a2xt3-WPx0-gvNgc?e=KIDiKW>
Slides: <https://1drv.ms/p/c/177f4cc807f3bf5e/IQDvvlfb-uYcRpXXlyERlaERASI3fx_C_5rrr34aOMvnsOo?e=yuGyOb>
