# D3: the loadings, and what the components are

24 columns in, standardised; blanks median-filled (the brief's reference run) so the numbers can be checked; the sensitivity to my own fill (hba1c from glucose, with noise) is at the bottom. Chosen k = **4** by the elbow rule; the 95% rule would give k = 19.

| component | variance | five largest loadings | a name (five words) |
|---|---|---|---|
| **PC1** | 18.0% | glucose_mgdl +0.41, bmi +0.38, trig_mgdl +0.36, hdl_mgdl -0.35, hba1c_pct +0.35 | Glucose, weight and lipid burden |
| **PC2** | 14.0% | vitd_ngml +0.43, hb_gdl +0.43, platelets_k +0.42, ferritin_ngml +0.42, albumin_gdl +0.37 | Blood count and nutritional status |
| **PC3** | 12.2% | creatinine_mgdl +0.47, ast_u +0.46, alt_u +0.38, potassium_mmol +0.27, wbc_k +0.27 | Kidney and liver enzyme load |
| **PC4** | 8.6% | dbp_mmhg +0.58, sbp_mmhg +0.56, pulse_bpm +0.40, age_years +0.24, trig_mgdl -0.15 | Blood pressure, pulse and age |

**Accounting for the column that goes the other way.** In PC1 `hdl_mgdl` is -0.35 while glucose, BMI, triglycerides and HbA1c are positive. A caption that says 'the metabolic component' has to say that high PC1 means *high glucose, high weight, high triglycerides and LOW HDL*: that is the metabolic-syndrome pattern, in which low HDL is part of the bad end, so the sign is the clinically expected one and not a small loading (|0.35| is among the five largest). PCA was never told that these columns were related.

**Sensitivity to the fill.** With hba1c filled from glucose instead of its median, the scree changes from 18.0, 14.0, 12.2, 8.6, 4.9 to 18.7, 14.0, 12.2, 8.6, 4.9 and the hba1c loading on PC1 from 0.35 to 0.39. The pattern, the k = 4 elbow and the names do not move; the median fill shrinks HbA1c's share of the metabolic axis a little, as Task B predicts.

**What the picture must not be read as.** PC1-PC4 hold 52.7% of the variance, so nearly half is elsewhere; a component is a direction in the columns that varies most, not a cause; and these four groups were not given to PCA, which found them from the correlations alone.
