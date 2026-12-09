# D1: The Five-Patient Derivation, Every Step

Plain NumPy and arithmetic: no `PCA()` is called until the comparison at the end.

**Means.** BMI: (24 + 26 + 28 + 30 + 32) / 5 = **28**; SBP: (118 + 126 + 122 + 130 + 134) / 5 = **126**.

**Deviations from the mean.** BMI [-4.0, -2.0, 0.0, 2.0, 4.0], SBP [-8.0, 0.0, -4.0, 4.0, 8.0].

**Variances (n-1 = 4).** BMI: (16 + 4 + 0 + 4 + 16) / 4 = 10, SD = sqrt(10) = **3.162278**; SBP: (64 + 0 + 16 + 16 + 64) / 4 = 40, SD = sqrt(40) = **6.324555**.

**Steps 1-2, standardise: z = (x - mean) / SD.**

| Patient | z(BMI) | z(SBP) |
|---|---:|---:|
| 1 | -1.26491 | -1.26491 |
| 2 | -0.63246 | +0.00000 |
| 3 | +0.00000 | -0.63246 |
| 4 | +0.63246 | +0.63246 |
| 5 | +1.26491 | +1.26491 |

**Step 3, covariance of the standardised columns.** Diagonal: sum(z²)/4 = 4/4 = 1 for each. Off-diagonal: sum(z_BMI × z_SBP)/4 = 3.6000/4 = **0.9000**. So S = [[1, 0.9], [0.9, 1]].

**Steps 4-6, eigenvalues.** det(S - λI) = (1 - λ)² - 0.9² = 0, so 1 - λ = ±0.9 and λ = 1.9 and 0.1 (equivalently λ² - 2λ + 0.19 = 0).

**Step 7, eigenvectors.** For λ = 1.9: (S - 1.9I)w = 0 gives -0.9w₁ + 0.9w₂ = 0, so w₁ = w₂. Normalising to length 1: **w₁ = (0.707107, 0.707107)**.

For λ = 0.1: 0.9w₁ + 0.9w₂ = 0, so w₂ = -w₁: **w₂ = (-0.707107, 0.707107)** (up to sign).

**Step 8, perpendicular?** w₁ · w₂ = (0.707107)(-0.707107) + (0.707107)(0.707107) = **0.0**. It had to be zero: S is symmetric (cov(a,b) = cov(b,a)), and the eigenvectors of a symmetric matrix that belong to different eigenvalues are always orthogonal.

Proof in one line: λ₁(w₁ · w₂) = (Sw₁) · w₂ = w₁ · (Sw₂) = λ₂(w₁ · w₂), so (λ₁ - λ₂)(w₁ · w₂) = 0. Since λ₁ ≠ λ₂, the dot product must be zero.

**Step 9, scores = Zw.**

| Patient | PC1 | PC2 |
|---|---:|---:|
| 1 | -1.78885 | +0.00000 |
| 2 | -0.44721 | +0.44721 |
| 3 | -0.44721 | -0.44721 |
| 4 | +0.89443 | +0.00000 |
| 5 | +1.78885 | +0.00000 |

**Step 10, explained variance ratio.** 1.9 / 2 = **0.95** and 0.1 / 2 = **0.05**.

**Check.** var(PC1 scores, ddof=1) = 1.9000 and var(PC2 scores, ddof=1) = 0.1000. These are the eigenvalues because each eigenvalue represents the variance along its principal component direction.

## All three agree

- **By hand:** λ = [1.9, 0.09999999999999998], explained ratio = [0.95, 0.04999999999999999], w₁ = [0.707107, 0.707107], w₂ = [-0.707107, 0.707107].
- **`edalib.pca_fit(standardise=True)`:** ratio = [0.95, 0.05], components = [[0.707107, 0.707107], [-0.707107, 0.707107]].
- **`sklearn.PCA` on a `StandardScaler` matrix:** ratio = [0.95, 0.05], components = [[0.707107, 0.707107], [-0.707107, 0.707107]].
- Directions equal up to sign: **True**; ratios equal: **True**.

The `StandardScaler` divides by the population standard deviation (n), whereas the hand calculation uses the sample standard deviation (n-1). Therefore, its z-scores are 0.8944 times the hand-calculated values, and its eigenvalues are 1.52 and 0.08. However, the explained variance ratios remain 0.95 and 0.05.

## The Two Explanations the Brief Asks For

**1. Why do the eigenvalues add up to the number of columns?**

λ₁ + λ₂ = 2 = the number of columns. Each standardised column has variance 1, so the total variance is the trace of S, which is 1 + 1 = 2 for two columns (and p for p columns). The trace of a matrix equals the sum of its eigenvalues, so the eigenvalues divide the same total variance into different parts. PCA redistributes variance; it does not create or lose any. That is also why the explained variance ratio divides by 2 here and by 24 in D3.

**2. Why is the covariance matrix also the correlation matrix after standardisation?**

S came out as [[1, 0.9], [0.9, 1]], the correlation matrix, because the columns were standardised first. The covariance matrix of z-scores is the correlation matrix: cov(z_a, z_b) = cov(a, b) / (SD_a × SD_b) = r. They are the same matrix because every standardised column has variance 1.

Without standardisation, we diagonalise the raw covariance matrix instead. BMI has variance 10 and SBP has variance 40, while the off-diagonal covariance is 0.9 × sqrt(10 × 40) = 18. Therefore, S_raw = [[10, 18], [18, 40]]. Its eigenvalues are approximately **48.431 and 1.569**, and PC1 explains approximately **96.9%** of the total variance. PC1 has a direction of approximately **[0.424, 0.906]**, giving more weight to SBP because it has a larger numerical scale. This demonstrates why standardisation matters when variables have different scales. That unit effect is the whole story of D2.