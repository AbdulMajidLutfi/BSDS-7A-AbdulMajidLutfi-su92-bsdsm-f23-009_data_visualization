# Week 9 — The model you wrote yourself: linear and logistic regression

One rule: no `.fit()`. Every coefficient, metric and curve in the
submission is produced by code the student wrote, with `numpy` and nothing
above it.

← [Back to the course index](../README.md)

| | |
|---|---|
| **What it checks** | Whether a student can write a model, not call one — and whether they can tell a number that is arithmetically correct from a number that is true — **CLO1 + CLO2** |
| **Format** | Five parts plus a bonus, marked out of 25 |
| **New material** | Only what breaks once you *fit* data rather than only process it |

## The case

The Ministry of Health's departed analyst left a memo with five claims:

- each extra clinic visit costs the system PKR 1,712, so cutting visits is
  the saving
- the cost model explains 93% of the variance and is ready to use
- it was solved with the normal equations, so the answer is exact
- gradient descent would not converge, which suggests the data is
  unsuitable for modelling
- the screening classifier is 91.8% accurate

Every one is arithmetically defensible. Every one is wrong. Four of the
five tasks are the refutations; the fifth is the model a careful analyst
would have built instead.

## Contents

| Path | What it is |
|---|---|
| `assignments/TASKS.md` | Five parts, a bonus, the hygiene marks and the deduction list |
| `assignments/selfcheck.py` | Thirty seconds to confirm the toolkits, the data, and the two hand-arithmetic files |
| `assignments/reglib.py` | **New this week** — nineteen functions and **zero solvers** |
| `assignments/vizlib.py` | **Week 3's, unchanged** |
| `assignments/edalib.py` | **Week 8's, unchanged** — `twin_columns()` returns in Task A |
| `assignments/data/` | Two real-sized CSVs, three hand-arithmetic files, one GeoJSON, and `DATA_DICTIONARY.md` |

`geolib`, `tslib` and `dashlib` are not carried forward. There is a
district column in both files and it joins the Week 5–8 geometry, but
nothing this week is a map.

## Assignments

| Task | Covers | Marks |
|---|---|---|
| Setup & hygiene | Structure, reproducibility, the stated seed, raw data unmodified | 2 |
| A | **The design matrix** — audit, rank, conditioning, the dummy trap, what may enter `X` | 3 |
| B | **Linear, five ways** — normal equations ×2, Cholesky, QR, SVD, then gradient descent | 4 |
| C | **Is it any good** — six metrics from scratch, the R² claim, the sign flip, residuals | 4 |
| D | **Logistic, twice** — gradient descent and Newton/IRLS, agreeing to 4 × 10⁻⁸ | 4 |
| E | **The honest number** — confusion, PRF, ROC and AUC by hand, a threshold from costs | 3 |
| F | *Bonus, reported separately* — ridge, a solver benchmark, Poisson, multinomial, or a bootstrap | 5 |

Full brief in [`assignments/TASKS.md`](assignments/TASKS.md).

## What makes this week different

**The deliverable is a procedure, not a picture.** Every week to Week 8
ended in something you could look at. This week ends in `mylib.py` — a
file of functions that take `X` and `y` and return numbers — and the four
ways it can be silently wrong are the week's content.

1. **The matrix was singular and nothing told you.** `region` has four
   levels; encode all four beside an intercept and `X` is 14 columns of
   rank 13. `np.linalg.inv()` does not raise. Of the four solvers run on
   that matrix, three fit the data identically at R² = 0.8307 while
   returning completely different coefficients, and the fourth —
   `inv(X′X)` — returns an **R² of −111.02**, worse than predicting the
   mean, on its own training data.

2. **Gradient descent did not fail; the units did.** sd(income) is
   **248,695** and sd(bmi) is **4.69**, a ratio of **53,027**. On the raw
   columns η = 0.1 and η = 10⁻⁶ both diverge inside three steps, while
   η = 10⁻¹² and η = 10⁻¹⁴ have not moved β off zero after twenty thousand.
   Standardised, the identical code converges in **617** iterations to a
   `J` that matches the QR answer to eight decimals.

3. **The coefficient changed sign.** An extra clinic visit is worth
   **+PKR 1,712** in a simple regression and **−PKR 573** once severity is
   held. Severity correlates **+0.855** with visits and drives cost at
   **+PKR 2,837** a point. Hold severity to within one point and **all nine
   bands** are negative; use equal-count deciles and **all ten** are. This
   is Week 7's reversal and Week 8's pooled-vs-within correlation, for the
   third time, now as a regression coefficient.

4. **The score was about the base rate.** Test prevalence is **0.0764**, so
   predicting "clear" for all 720 patients scores **0.9236**. The honest
   model scores **0.9181** — *below* the baseline — finds **one** of 55
   diagnosed patients at t = 0.50, and has an **AUC of 0.7383**, which is
   to say it ranks perfectly usefully. At t = 0.70 it predicts "clear" for
   everybody and records its **best accuracy of the entire sweep**.

**Two solvers, two different reasons to exist.** IRLS converges on the raw
unstandardised columns in **9 iterations**; gradient descent needs
standardising and **1,055 steps** to reach the same log-loss to eight
decimal places. Asking why Newton's method is indifferent to the scale of
a column, and what it pays for that, is a whole mark.

**scikit-learn appears exactly twice,** in Task B6 and Task D5, as an
oracle to check the student's own answer against — expected agreement
3.8 × 10⁻⁹ for OLS and 8.2 × 10⁻⁶ for logistic. Anywhere else it is an
automatic deduction. This is the first week where using the obvious tool is
the failure.

## The datasets

Synthetic, fixed seed, generated for CDB601220. The geography is the same
fictional federation as Weeks 5–8, and `regions.geojson` is byte-identical
to Week 8's.

| File | Rows | Cols | What it carries |
|---|---|---|---|
| `clinic_costs.csv` | 1,400 | 16 | One patient-year. Nine measured columns, a four-level region, three cost **components that sum to the target**, and the target |
| `screening_outcomes.csv` | 2,400 | 12 | One screening visit. Seven clinical columns, sex, one column recorded **after** the outcome, and a 0/1 diagnosis at 9.3% prevalence |
| `ols_five.csv` | 5 | 3 | The lecture's five students — ŷ = 20 + 10x, R² = 10/11 |
| `ols_six.csv` | 6 | 4 | Two orthogonal predictors, so **X′X = diag(6, 4, 6)** and β = (50, 8, 3) exactly |
| `logit_four.csv` | 4 | 3 | The lecture's four students — perfectly separable on purpose |
| `regions.geojson` | 24 | — | Plain GeoJSON, no `geopandas` |

The two hand files **reuse the lecture's worked examples unchanged**, so a
student who followed the lecture already knows what the answers have to be
and is checking their code, not their arithmetic. `ols_six.csv` is new and
is built so that `(X′X)⁻¹ = diag(1/6, 1/4, 1/6)` can be written down
without a computer — the file you check matrix code against before
pointing it at 1,400 rows.

## The distinction the week turns on

**A number that is arithmetically correct is not a number that is true.**
Every wrong answer this week is correctly computed. The memo's R² of 0.931
is real; it just contains a component of the target. The +1,712 is real; it
just answers a question about severity. The 91.8% accuracy is real; it is
just worse than doing nothing. No amount of checking the arithmetic finds
any of them, which is why the week is about what you put into the model and
what you compare the output against — never about the algebra.

## Expected results

Recomputed from the committed files with the published seed and split,
before the brief was written. The full set, grouped by task, is in
`TASKS.md`.

| Check | Expected |
|---|---|
| Honest design matrix / with all four dummies | **1400 × 13, rank 13** / **1400 × 14, rank 13** |
| cond(X) for those two | **2.518 × 10⁶** / **2.454 × 10²¹** |
| R² of `annual_cost` on its three components | **1.0000000000** |
| sd(income) / sd(bmi) / ratio | **248,695** / **4.69** / **53,027×** |
| `ols_six`: X′X, X′y, β | **diag(6, 4, 6)**, **(300, 32, 18)**, **(50, 8, 3)** |
| … SSE / SST / R² / σ² / se(β₁) / t(β₁) | **12** / **322** / **155/161** / **4** / **1.0** / **8.0** |
| `ols_five`: β / R² / RMSE / MAE | **(20, 10)** / **10/11** / **4.472136** / **4.000000** |
| Five OLS solvers agree to | **< 4 × 10⁻⁹** |
| On the singular matrix, max\|β\|: inv / solve / QR / pinv | **2.1e5** / **2.1e5** / **4.4e16** / **6.6e3** |
| … and their R²: inv / the other three | **−111.023525** / **0.830681** |
| GD raw, η = 0.1 / 10⁻⁶ / 10⁻¹² / 10⁻¹⁴ | diverged / diverged / stalled / stalled |
| GD standardised: iterations / J / vs QR | **617** / **3,148,538.29743937** / **1.05 × 10⁻¹¹** |
| Split: costs / screening | **979 / 421** · **1680 / 720** |
| **Memo's cost model:** train R² / test R² | **0.930530** / **0.938909** |
| **Honest cost model:** train R² / test R² / RMSE / sd(y) | **0.827416** / **0.835934** / **2,535.87** / **6,100.60** |
| R² with 5 noise columns added / adjusted R² | **0.830681 → 0.831618** / **0.829217 → 0.829546** |
| **SIGN FLIP:** simple / multiple / severity | **+1,711.87** / **−572.65** / **+2,837.24** |
| r(visits, severity) / bands negative / deciles negative | **+0.855** / **9 of 9** / **10 of 10** |
| `logit_four`: J at w=b=0 / ∂J/∂w / after one step / boundary | **ln 2** / **−0.5** / **w = 0.5** / **2.5** |
| IRLS: iterations / log-loss | **9** / **0.28036271** |
| GD standardised: steps / log-loss / vs IRLS | **1,055** / **0.28036271** / **4.0 × 10⁻⁸** |
| sklearn vs our QR / vs our IRLS | **3.8 × 10⁻⁹** / **8.2 × 10⁻⁶** |
| Test prevalence / do-nothing accuracy | **0.076389** / **0.923611** |
| Confusion at t = 0.50 — TP/FN/FP/TN | **1** / **54** / **5** / **660** |
| Accuracy / precision / recall / F1 | **0.918056** / **0.166667** / **0.018182** / **0.032787** |
| AUC: trapezoid / concordant pairs / sklearn | **0.73834586** (all three) |
| Ten-case hand check | **16 of 25 pairs → AUC 0.64** |
| Best F1 threshold | **t = 0.10**, F1 **0.257840** |
| **The leak:** accuracy / F1 / AUC / odds ratio | **0.966667** / **0.796610** / **0.968530** / **614.05** |

The Ministry did not discover that clinic visits cost money, and it did not
build a classifier that works. It read a pooled slope as a patient effect,
put a piece of the answer into the model, and reported an accuracy that a
constant beats.

## Carried forward

`TASKS.md` opens with a table mapping every Week 1–8 idea to the task where
it returns. The three load-bearing ones:

- **Week 7's reversal**, now in its third form. A rate in Week 7, a
  correlation in Week 8, a regression coefficient here — same confounding,
  three different objects, and the student should recognise it unprompted
  by now.
- **Week 8's scaling lesson**, which was about PCA and variance and is now
  about gradient descent and step size. Same cause, different victim.
- **Week 8's `after` column**, which this week must be not only found but
  **priced**: +0.049 accuracy, +0.764 F1, +0.230 AUC, and an odds ratio of
  614 that is the diagnosis written twice.

## Teacher material

The generator, the model answers and the reference numbers are **not** in
this repository, and `.gitignore` blocks `*TEACHER*`, `*_KEY*`, `*ANSWER*`,
`solution/` and `make_task.py` from ever being committed. Every expected
value above is reproducible by a student from the committed data with the
published seed, which is why the brief gives confirmations rather than
mechanisms.

## One sentence to leave with

A library will fit anything you hand it, converge on nothing, invert a
singular matrix without comment and report a score that belongs to the base
rate — so the only part of a model you can actually vouch for is the part
you understand well enough to have written yourself.
