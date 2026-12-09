# Week 8: reduce, select, and report an honest number (CDB601220)

Run from this folder with `data/` and the course toolkits (`vizlib.py`, `geolib.py`, `dashlib.py`, `edalib.py`) beside the scripts:

1. `pip install -r requirements.txt`
2. `python3 partA_process.py`: audits `data/`, writes `clean/`, `partA_audit.txt`, `partA_decisions.md` (run FIRST; everything reads `clean/`).
3. `python3 partB_stats.py`: `partB_stats.csv`, `partB_imputation.md`.
4. `python3 partC_figures.py`: `partC_1.png` to `partC_4.png` (also appends a colour check to `partA_audit.txt`).
5. `python3 partD_pca.py`: `partD_hand.md`, `partD_memo.md`, `partD_loadings.md/.csv`, `partD_scree.png`, `partD_scores.png`.
6. `python3 partE_models.py` (about 2 minutes, needs scikit-learn): `partE_note.md`, `partE_models.csv`, `partE_models.png`.

Raw files in `data/` are never modified; no CSV is edited by hand. Random seed 8 (Task B), 0 (t-SNE sample), 0-9 (CV folds) as stated in each script.
All data is synthetic. Part F (bonus) was not attempted.
