# Part E: reduce, select, and report an honest number

All figures are from `partE_models.py` (5-fold stratified CV, every fill/scale/selection/PCA/LDA step inside the pipeline, label `diagnosis`, 25.9% positive). Where the brief publishes a number mine is beside it; every difference is at most 0.001 and the model table also gives the mean and spread over ten fold-seeds so you can see that 0.001 is noise.

## E1. The column that must not be there

`meds_dispensed` is the `after` column: the pharmacy dispenses at the *end* of the visit, after the clinician has decided. Alone it scores **0.9686** accuracy (the do-nothing baseline of always saying 'negative' is 0.7410) and AUC 0.9689; it agrees with `diagnosis` in all but 283 of 9,000 patients (r = +0.92). The 24 measured columns score **0.8704 / AUC 0.9260**; add the one 0/1 column and they jump to **0.9753 / AUC 0.9938**. A single flag that beats the whole laboratory panel is the signature of a consequence, not a cause. A model that includes it is not a screening model: a screening model is for the patient who has *not yet been seen by the clinician*, to say who should be, and for that patient `meds_dispensed` does not exist yet. The 0.994 AUC it buys makes it the most dangerous column in the file, not the best: it would look like a triumph in a validation table, get deployed, and then predict nothing at the one moment it is needed, while the clinic's dispensing records would silently become the 'prediction'. I remove it from every feature set (it stays in `clean/` only as a record).

## E2. Selection against extraction

- `VarianceThreshold(0.01)` is a unit trap: on standardised data it drops **0** of 32 columns (31 panel columns plus `consent_flag`; every variance is 1); on raw data it drops **1** (consent_flag, variance 0.000666). The raw rule would drop any column that happens to be written in small numbers and keep a column of rupees, which is D2's mistake in reverse. I use `edalib.constant_columns()`, which is scale-free (it flags `consent_flag`: 99.93% of rows are 1), and I would state the threshold's unit anywhere else. (The constant `panel_version` is text, so neither filter sees it; Task A drops it for that reason.)
- Correlation filter at |r| > 0.95: the columns with a partner are `glucose_mgdl`, `glucose_mmol`, `chol_total_mgdl`, `ldl_calc_mgdl`: two redundancy pairs, both a *derived* column beside its parent (glucose; cholesterol/LDL), which is what Task A excluded.
- `SelectKBest(f_classif, k=10)` keeps `age_years`, `bmi`, `sbp_mmhg`, `dbp_mmhg`, `glucose_mgdl`, `glucose_mmol`, `hba1c_pct`, `hdl_mgdl`, `trig_mgdl`, `crp_mgl`: the same ten as the brief, **including both glucose columns**. A filter scores every column on its own, so two copies of one measurement score identically and both get in. A filter cannot see redundancy; that is the one thing extraction can do and selection cannot.

| model | accuracy (seed 0) | AUC (seed 0) | brief acc / AUC | accuracy, 10 seeds | AUC, 10 seeds |
|---|---|---|---|---|---|
| All 24 columns | 0.8704 | 0.9260 | 0.8707 / 0.9260 | 0.8706 +- 0.0004 | 0.9258 +- 0.0003 |
| SelectKBest(k=10) | 0.8707 | 0.9264 | 0.8708 / 0.9264 | 0.8711 +- 0.0005 | 0.9263 +- 0.0001 |
| LDA, 1 component | 0.8703 | 0.9242 | 0.8701 / 0.9242 | 0.8704 +- 0.0008 | 0.9240 +- 0.0003 |
| PCA, k = 2 | 0.8366 | 0.8856 | 0.8360 / 0.8854 | 0.8369 +- 0.0003 | 0.8857 +- 0.0002 |
| PCA, k = 4 | 0.8541 | 0.9054 | 0.8537 / 0.9053 | 0.8544 +- 0.0005 | 0.9054 +- 0.0001 |
| PCA, k = 6 | 0.8620 | 0.9179 | 0.8613 / 0.9178 | 0.8627 +- 0.0007 | 0.9178 +- 0.0001 |
| PCA, k = 10 | 0.8656 | 0.9184 | 0.8656 / 0.9183 | 0.8649 +- 0.0005 | 0.9182 +- 0.0002 |
| PCA, k = 19 | 0.8686 | 0.9226 | 0.8686 / 0.9226 | 0.8674 +- 0.0007 | 0.9224 +- 0.0002 |
| PCA, k = 24 | 0.8704 | 0.9260 | 0.8708 / 0.9260 | 0.8706 +- 0.0005 | 0.9258 +- 0.0003 |

What the table says: **the 95% rule is not free and not best** (k = 19 scores AUC 0.9224, below the ten real columns' 0.9263, for nineteen axes nobody can name). **The elbow was the better buy** (k = 4 gets 98.1% of the full model's accuracy and 97.8% of its AUC from 4 numbers instead of 24). **LDA reaches 0.8704 / 0.9240 with ONE component**, within about 0.001-0.002 of all 24 columns: with two classes LDA can only make one discriminant, and it asks where the classes are most separated, the question the task is about, whereas PCA asks where the data are most spread out. SelectKBest(10) and all 24 are a tie (differences of 0.0005 are inside the seed-to-seed spread).

**Recommendation to the Ministry: use feature selection rather than PCA extraction for this dataset.** SelectKBest with ten features achieves an accuracy of 0.8711 and an AUC of 0.9263 across ten seeds, essentially matching the full 24-column model. It also retains actual, identifiable measurements that clinicians can interpret. However, the selected features include both `glucose_mgdl` and `glucose_mmol`, which represent the same underlying measurement. This redundancy should be considered before deployment. I would retain the ten-feature result as the measured comparison and investigate whether removing the duplicate glucose column affects performance before finalising the clinical feature set. LDA's single component is also a strong alternative, while PCA requires more components to approach the same performance.

**This is not a general result.** Selection wins here because the Ministry needs interpretable columns *and* because the signal is nearly linear and carried by a few columns. Extraction would win if (a) the signal were spread thinly over many correlated columns, so that no ten of them carried it (imaging, genomics, spectra); (b) there were far more columns than patients, so that selecting among them overfits; or (c) the columns were noisy copies of one latent state, so that averaging them (which a component does) removes noise a filter keeps.

**t-SNE.** I did not put a t-SNE figure in the submission: t-SNE is for looking at and nothing else, and a figure would have to carry four warnings. The numbers show why: Spearman correlation between the embedded and the real 24-D pairwise distances on a random 2,000-patient sample:

| embedding | distance fidelity (Spearman) | brief |
|---|---|---|
| PCA 2-D | +0.688 | +0.695 |
| t-SNE perplexity 5 | +0.478 | +0.479 |
| t-SNE perplexity 30 | +0.522 | +0.546 |
| t-SNE perplexity 50 | +0.537 | +0.528 |
| two seeds, same perplexity | +0.947 | +0.977 |
| t-SNE of 1200 x 24 Gaussian noise | +0.265 | +0.259 |

The last row is the one to take seriously: t-SNE draws tidy blobs from data that has no clusters at all, so 'the t-SNE shows four groups' is not evidence of four groups. (My sample is a random 2,000 patients and the brief's is not stated, so figures differ in the second decimal. The 'two seeds' row uses a PCA start, which makes two runs nearly identical; with a random start two runs agreed only at +0.70 when I tried it, a second reason not to read positions.)

## E3. The memo's fourth claim

The memo: *'on the pilot cohort we can predict which questionnaire version a patient received with 66% accuracy, which suggests the two versions were not given out evenly.'* `questionnaire_arm` came from the registry's random number generator at check-in; r(diagnosis, arm) = -0.0008.

Pilot cohort: **200** rows, arm balance **105 / 95**, chance (majority class) **0.5250**. 31 numeric panel columns, median-filled (medians from all 9,000 rows, as specified), expanded to **496** pairwise products, `SelectKBest(f_classif, k=10)`, logistic regression, `StratifiedKFold(5, shuffle=True)` averaged over seeds 0-9.

| configuration | honest (everything in the pipeline) | leaked (scaled and selected on all rows first) | gap |
|---|---|---|---|
| pilot 200 rows, 496 products, k = 10 | **0.5275** (sd 0.0372) | **0.6610** (sd 0.0195) | **+0.1335** |
| pilot 200 rows, no products, k = 8 | 0.4845 | 0.5580 | +0.0735 |
| all 9,000 rows, 496 products, k = 10 | 0.4951 | 0.5168 | +0.0217 |

The honest number is **0.5275 against a chance rate of 0.5250**: chance, to three decimals, which is the correct answer and what the memo should have said. The 66% is the leaked column of this table.

**1. Where the 13 points came from.** Nothing in those 200 patients predicts the arm, so the 496 product columns are 496 noise columns. `SelectKBest` ranks each one by its F-statistic against the 200 labels, and the best 10 of 496 noise columns will always look related to the label *in the rows it ranked them on*: the winner of a 496-way lottery is, by construction, the column that happened to line up with those 200 labels. Shown all 200 labels first, the selector chose columns that fit them by luck, and cross-validation then 'tested' on rows whose labels had already picked the columns, so the test rows were not unseen. That is guaranteed to beat chance on those rows and guaranteed to vanish on new ones.

**2. Why the gap shrinks as the data grows.** At 9,000 rows the same configuration has a gap of **+0.0217**, 0.16 of the +0.1335 at 200 (between a sixth and a fifth; the brief says roughly a fifth). With more rows a noise column's correlation with the label is estimated more tightly around zero, so the luckiest of 496 is less lucky: the best chance correlation shrinks like 1/sqrt(n). The uncomfortable part: leakage is largest exactly when the sample is smallest, which is exactly when you most want to believe your number (a 200-patient pilot, a rare disease, a first study). It does not reach zero at 9,000 rows because 496 noise columns still produce a best column.

**3. What it would have taken to catch this by reading the code.** The leaked version is three lines shorter and reads better: `X = scaler.fit_transform(X)`, `X = SelectKBest(k=10).fit_transform(X, y)`, then `cross_val_score(model, X, y)`. In a colleague's script I would look for any `.fit()` or `.fit_transform()` called on the whole dataset, and for the **label `y` appearing before the cross-validation starts**: a step that has seen `y` and sits outside the loop is leaking. The structural habit that makes the mistake impossible rather than unlikely: **put every step that learns anything (imputer, scaler, selector, PCA, the model) inside one `Pipeline` and hand only the pipeline to the cross-validator**, so the only way to fit a step is on a training fold.

### My own Tasks A-D, honestly

Every fill, scale, drop, selection and PCA fit in Tasks A-D was fitted on all 9,000 rows. That is not the same as saying they all leak; the distinction is what each of them was *for*.

- **Fine as they are, because they only ever described the data:** the Task A repairs (spellings, dates, swapped pressures, codes to NaN, the duplicate rule) use no label and no statistic learned from the rows; Task B's statistics, missingness test and imputation comparison; every Task C figure; D2's scale-sensitivity result; D3's scree, loadings and score plot (a description of this file's variance structure, which is what the Ministry asked for); and the choice of the 24 core columns, which came from the data dictionary's `kind` labels and from what each column measures, not from looking at `diagnosis`.
- **Would have to move inside a pipeline if the Ministry asked me to predict `diagnosis` tomorrow:** (1) the median fills (medians from training rows only; the all-9,000 median used in D and in the E3 specification is a small leak of test rows' feature values); (2) Task B's hba1c-from-glucose regression fill (slope and residual sd fitted on the training fold); (3) the `StandardScaler`; (4) any PCA or LDA used as a feature (fitted on the training fold, applied to the test fold); (5) any column selection by score (`SelectKBest`, a correlation filter), done inside the folds as E2 does. The first four leak the test rows' own *features* a little; the fifth uses the *label* and is the dangerous kind, which is why E2 already runs it inside the pipeline.
- **One that deserves its own flag:** the recommendation to keep the ten SelectKBest columns used all 9,000 labels to choose them. It is a recommendation about which columns to *collect*, not a score (the table's scores refit the selector in every fold), but before the Ministry deploys those ten they should be re-validated on patients not used to pick them.
