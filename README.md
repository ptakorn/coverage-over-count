# Coverage over Count — code and results

Code and per-run results for the paper *Coverage over Count: Concentrated Sampling, Not Budget Size, Limits Minority-Class Performance in Multilingual Text Classification* (submitted to *Information*, MDPI).

All experiments run on a CPU (developed on 2 cores, 7 GB RAM, no GPU). Run every command from the repository root.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./download_data.sh          # public corpora + encoder checkpoints
```

## Reproducing the paper

| Paper section | Command | Output |
|---|---|---|
| Embeddings (XLM-R, mE5) | `python scripts/emb_run.py <clinc150\|banking77\|massive_th> tfidf,me5,xlmr results/emb_<dataset>.json` | `emb_cache/*.npy` |
| Embeddings (WangchanBERTa, Thai) | `python scripts/embed_wcb.py` | `emb_cache/massive_th_wcb_*.npy` |
| Main experiment, Sec. 5.1–5.5 | `python scripts/v2.py <dataset> <tfidf\|me5> results/v2_<dataset>_<basis>.csv` (6 runs) | `results/v2_*.csv` |
| Confidence intervals and tests | `python scripts/analyze_v2.py` | `results/v2_contrasts.csv`, `results/v2_levels.csv` |
| Without class weights, Sec. 5.7 | `CW=none python scripts/v2_cw.py <dataset> tfidf results/nocw/v2_nocw_<dataset>_tfidf.csv` (3 runs), then `python scripts/analyze_nocw.py` | `results/nocw/*.csv` |
| Oversampling (ROS, SMOTE, EDA), Sec. 5.8 | `python scripts/v2_os.py <dataset> results/os/os_<dataset>.csv` (3 runs), then `python scripts/analyze_os.py` | `results/os/*.csv` |
| Synthetic-to-real transfer and real-corpus dispersion, Sec. 5.10 | `python scripts/synth_transfer.py` | `results/synth_transfer.csv`, `results/real_dispersion.csv` |
| Fine-tuning, Banking77 (Sec. 5.6) | `python scripts/ft_3ep.py results/ft_banking77_3ep.csv 3` and `python scripts/ft_6ep_full.py results/ft_banking77_6ep.csv 3` | `results/ft_banking77_{3ep,6ep}.csv` |
| Semi-synthetic benchmark, Sec. 5.7 | `python scripts/semi.py 0 1 results/semi_all.csv` | `results/semi_all.csv` |
| Token-level synthetic grid | `python scripts/grid.py 0 1 results/grid_all.csv` and `python scripts/grid2.py 0 1 results/grid2.csv` | |
| Phrase-level synthetic grid | `python scripts/grid3.py 0 1 results/grid3.csv` and `python scripts/grid4.py 0 1 results/grid4.csv` | |
| Figures | `python scripts/figs_v2.py` | `latex/figures/*.pdf` |

Run `emb_run.py` before `v2.py`: the main experiment reads cached embeddings from `emb_cache/`.

`scripts/cc_lib.py` holds the shared protocol, the dispersion index (`ev8_excess`), and both synthetic generators (`generate`, `generate_phrase`).

## Results included

`results/` contains the per-run outputs used for every table and figure:

- `v2_raw_all.csv` — main experiment, one row per dataset × cluster basis × representation × draw × n × k × seed
- `v2_contrasts.csv` — means, 95% bootstrap CIs, Wilcoxon p-values and Holm-adjusted p-values (Table A2)
- `v2_levels.csv` — mean minority-class F1 per condition (Table 2, Figure 2)
- `semi_all.csv`, `synthetic_grid_all.csv`, `phrase_grid_both.csv` — semi-synthetic and synthetic grids (Tables 3, A3, A4; Figures 5, 6)
- `ft_banking77_3ep.csv`, `ft_banking77_6ep.csv` — fine-tuning experiment (Table 5)

## Data

All real corpora are public and are downloaded by `download_data.sh`: CLINC150 (CC BY 3.0), Banking77 (CC BY 4.0), MASSIVE th-TH (CC BY 4.0), Wisesight Sentiment (CC0). The template-generated English–Thai email corpus used as a contrast case is synthetic and is distributed separately with that label.

## Licence

Code: MIT. Results files: CC BY 4.0.
