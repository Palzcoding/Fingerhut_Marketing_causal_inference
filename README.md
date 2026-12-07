# STATS 420 Final Project: Do promotions help Fingerhut customers complete their journey?

Final project for UCLA STATS 420 (Causal Inference), Fall 2026. Option A: Fingerhut customer journey data.

We study whether `promotion_created` events (the non-randomized treatment) help customers who have
already placed an order move on to the down payment and shipment. The design is a landmark analysis
around the first order, with covariates taken only from events before the order.

## Repository layout

```
.
├── data/
│   ├── raw/                  ← raw data (not in Git, except the small event-definitions.csv)
│   └── processed/            ← intermediate results when running locally (not in Git)
├── notebooks/
│   ├── 01_cleaning.ipynb     ← CSV → parquet, journey ids, deduplication, derived columns
│   ├── 02_eda.ipynb          ← outcome labels, descriptive statistics, feasibility checks
│   ├── 03_causal_model.ipynb ← Question 1: landmark analysis table, balance, (estimation)
│   └── 04_figures.ipynb      ← figures for the report
├── src/
│   └── utils.py              ← shared paths, event-id constants and helper functions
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

## Team

| Member | Main responsibility |
|---|---|
| A | `01_cleaning` |
| B | `02_eda` |
| C | `03_causal_model` |
