# D2: the memo's third claim, reproduced and then explained

*"A PCA shows that 95% of the variation in the panel is a single factor."*

Reference run, as the brief specifies: the 9,000 cleaned rows, every blank median-filled (nothing dropped), the 31 numeric panel columns.

| | mean-centred only (what the memo ran) | standardised |
|---|---|---|
| PC1 share of variance | **99.997%** | 17.15% |
| PC2 | 0.0030% | 11.43% |
| k for 80 / 90 / 95% | 1 / 1 / 1 | 15 / 20 / 23 of 31 |
| PC1's biggest column | `income_household_pkr` (1.000) | `glucose_mgdl` (0.381) |

`income_household_pkr` is **99.9968%** of the raw total variance (sd 716,722 PKR); the smallest variance is `creatinine_mgdl` (sd 0.22); ratio 1.09e+13. PCA maximises variance, variance has units, and a rupee amount in the hundreds of thousands outweighs a creatinine in tenths of a mg/dL by thirteen orders of magnitude, so PC1 is just 'income', 99.997% of the time. **The memo's 95% is a fact about the units of the spreadsheet, and carries no information about any patient.** It would be 99.997% for any data set that had one rupee column in it.

Standardised, PC1 is 17.15% and 23 of the 31 dimensions are needed for 95%: there is no single factor. Its biggest loadings are `glucose_mgdl` +0.381, `glucose_mmol` +0.381, `bmi` +0.342. `glucose_mgdl` and `glucose_mmol` are the same measurement divided by 18.0182, so they vote twice for the same direction and nudge the axis toward glucose; that is the reason D3 drops the derived twins.

Complete-rows-only variant (as the brief notes): 
5,694 complete rows (the brief says 5,679; I have 15 more, and the 31-column standardised PC1 still matches its 17.15%) give standardised PC1 17.61% against 17.15% median-filled; it changes nothing that matters.
