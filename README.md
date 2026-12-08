# STATS 420 Final Project: Do promotions help Fingerhut customers complete their journey?

Final project for UCLA STATS 420 (Causal Inference), Fall 2026. Option A: Fingerhut customer journey data.

We study whether `promotion_created` events (the non-randomized treatment) move customers forward in the journey:

- **Q1 (observational, main):** among customers who placed an order but are still "stuck" L days later
  (no down payment cleared, not shipped), does a promotion in those L days raise the chance of shipment
  in the next 60 days? Landmark design; adjustment for pre-order history and calendar time; g-formula, IPW and AIPW.
- **Q2 (natural experiment, Layer 3 / counterfactual):** on the mass-send day 2022-02-01, 85% of
  approved-but-not-yet-ordered customers received a promotion, versus <0.5% on January Tuesdays. Using the date
  as an instrument, we ask: *among customers who received the promotion and then ordered within 7 days, what
  share would not have ordered without it?* (probability of necessity PN, plus PS and PNS, for compliers;
  point-identified under outcome monotonicity, Tian–Pearl bounds without it).

## Repository layout

```
.
├── data/
│   ├── raw/                  ← raw data (not in Git, except the small event-definitions.csv)
│   └── processed/            ← intermediate results when running locally (not in Git)
├── notebooks/
│   ├── 01_cleaning.ipynb     ← CSV → parquet, journey ids, deduplication, derived columns
│   ├── 02_eda.ipynb          ← outcome labels, descriptive statistics, feasibility checks
│   ├── 03_causal_model.ipynb ← Q1 landmark analysis + estimation + sensitivity; Q1/Q2 mass-send natural experiment
│   └── 04_figures.ipynb      ← figures for the report (written to out/figures/ on Drive)
├── src/
│   ├── utils.py              ← shared paths, event-id constants and helper functions
│   └── causal.py             ← design matrix, propensity score, g-formula / IPW / AIPW, SMD, E-value
├── results/                  ← small CSV tables of all estimates (copied from out/results/)
├── report/                   ← report.tex / report.pdf; make_figures.py rebuilds report/figures/ from results/
├── requirements.txt
└── README.md
```

Code comments and notebook section titles are in Chinese. Each cell is tagged, e.g. 【清理 3】 (cleaning step 3).

## Data

The main event log `export.csv` (~65M rows, 4.4 GB) is distributed through the course and is **not** in this repository.

- **On Google Colab (what we use):** put `export.csv` and `event-definitions.csv` in the shared Drive folder
  `MyDrive/STATS 420 Project` (it may show up as `STATS 420 Project (1)`). Outputs are written to its `out/` subfolder.
- **Locally:** put `export.csv` in `data/raw/`. Outputs are written to `data/processed/`.

`src/utils.py` detects which of the two applies.

## How to reproduce

1. Open a notebook in Colab (File → Open notebook → GitHub → `Palzcoding/Fingerhut_Marketing_causal_inference`).
2. Run the first cell 【准备 0】. It mounts Google Drive, clones this repository into `/content`, and imports `src/utils.py`.
3. Run the notebooks in order: `01_cleaning` → `02_eda` → `03_causal_model` → `04_figures`.

Steps 【清理 3】–【清理 5】 in `01_cleaning` take a while and overwrite `out/`. If the outputs already exist, skip them
(see the note at the top of that notebook). Processing is split into 8 buckets (`journey_id % 8`) so it fits in Colab memory.

Locally: `pip install -r requirements.txt`, then run the notebooks from the `notebooks/` folder.

## Key definitions

| Item | Definition |
|---|---|
| Treatment | `promotion_created` (ed_id 1) |
| Success | journey contains `order_shipped` (ed_id 28) |
| Failure | no `order_shipped` and ≥ 60 days of inactivity at the end of the data |
| Ongoing | otherwise (outcome not observed; never treated as failure) |
| Deduplication | one row per journey × `ed_id` × timestamp (~12.4% of raw rows dropped) |

## Results (summary)

All numbers are in `results/`. Risk differences are in percentage points (pp).

**Q1: promotion within L days after the order → shipped within 60 days after the landmark** (`results/q1_estimates.csv`)

| Landmark L | n (treated) | Unadjusted | AIPW ATE [95% CI] | RR | E-value (CI) |
|---|---|---|---|---|---|
| 3 days | 87,086 (9,174) | +3.0 | **+3.3 [2.1, 4.4]** | 1.11 | 1.46 (1.35) |
| 7 days (main) | 76,384 (11,708) | +2.9 | **+3.0 [2.1, 3.9]** | 1.14 | 1.55 (1.43) |
| 14 days | 69,133 (15,226) | +2.7 | **+2.3 [1.6, 3.0]** | 1.17 | 1.60 (1.47) |

- g-formula, IPW and AIPW agree within 0.5 pp. After weighting, every covariate has |SMD| ≤ 0.07
  (before: up to 0.34). Propensity scores lie in 0.01–0.49, so overlap is good (`results/q1_balance_L7.csv`).
- The effect is larger for phone orders (+6.3 pp [4.4, 8.1]) than for web orders (+1.4 pp [0.4, 2.5]).
  Trimming at 0.05 and dropping the calendar adjustment change little (`results/q1_sensitivity.csv`).
- An unmeasured confounder would need a risk-ratio association of about 1.55 with both the promotion and
  shipment to explain the main estimate away.
- On the mass-send day only 7% of these post-order customers got a promotion, so the natural experiment is a weak
  instrument for Q1 and is reported only as a check (`results/blast_estimates.csv`).

**Q2: mass-send day 2022-02-01 → placed an order within 7 days** (approved, not yet ordered; `results/blast_*.csv`,
Layer-3 quantities in `results/q2_counterfactual.csv`)

Layer 3 query: among compliers who received the promotion and then ordered within 7 days, what share would
**not** have ordered without it (probability of necessity, PN)?

| Specification | First stage | E[Y₁\|C] | E[Y₀\|C] | LATE (Layer 2) | **PN** | PS | Placebo ITT (Jan 25) |
|---|---|---|---|---|---|---|---|
| Linear calendar trend (preferred) | 0.84 | 2.06% | 1.43% | +0.63 pp [0.37, 0.89] | **30% [19, 41]** | 0.6% | +0.01 pp [−0.23, 0.31] |
| Feb 1 vs Jan 4–25 (no trend) | 0.84 | 2.00% | 1.01% | +0.99 pp [0.77, 1.21] | 50% [42, 56] | 1.0% | +0.26 pp [0.07, 0.42] |

- Order rates rise through January (1.05% → 1.64%), so the no-trend comparison fails its placebo test; the
  trend-adjusted specification passes it and is our preferred estimate.
- Interpretation: roughly **3 in 10** promotion-induced orders would not have happened without the promotion;
  the other 7 would have happened anyway. PS is small (0.6%): for a complier who would not order on their own,
  the promotion rarely tips them over.
- PN and PS are point-identified under outcome monotonicity (a promotion never stops someone from ordering).
  Without that assumption, Tian–Pearl bounds give PN ∈ [30%, 100%] and PNS ∈ [0.6%, 2.1%].
- The secondary outcome (7-day browse/cart/checkout) fails the trend placebo, so we do not interpret it.
- For Q1's population (stuck after ordering) only 7% received the mass-send promotion and the placebo tests fail,
  so the natural experiment is not informative for Q1.

## Limitations

- Q1 relies on no unmeasured confounding given pre-order history and calendar month; the company may target on
  data we do not see (credit scores). E-values quantify how strong such confounding would need to be.
- Promotions are recorded only as "created": we do not know whether the customer saw it, nor its content or value.
- Phone orders rarely log the down-payment event, which is why Q1 uses shipment as the main outcome.
- Q2 identifies a short-run (7-day) effect for one mass-send day and for compliers only; it assumes the date affects
  ordering only through the promotion (exclusion) and that, after a linear calendar trend, February 1 is comparable to
  January Tuesdays. PN additionally needs outcome monotonicity; without it only the bounds above are identified.

## Figures

`04_figures` writes these to `out/figures/` on Drive: `promotions_over_time.png`, `dag.png` (Q1),
`ps_overlap_L7.png`, `forest_q1.png`, `blast_by_date.png`, `dag_q2.png`, `q2_counterfactual.png`.

## Team

| Member | Main responsibility |
|---|---|
| A | `01_cleaning` |
| B | `02_eda` |
| C | `03_causal_model` |
