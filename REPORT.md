# Hotel Cancellation Risk Manager: Project Report

End-to-end machine learning project: predict whether a hotel booking will be canceled, explain the
predictions, and deliver the result as a validated Streamlit application.

---

## 1. Problem definition and data understanding

**Real-world problem.** Hotels lose revenue when booked rooms are canceled late or not at all, and they
lose revenue in the other direction when they over-correct and turn away guests. The front desk and
revenue team need an early warning, while there is still time to act (confirmation calls, deposit
reminders, overbooking limits).

**Intended users.** Reservations and revenue-management staff. They use the app as a decision aid. It
does not cancel or reject anything automatically.

**Objectives and measurable success criteria.**
- Rank bookings by cancellation risk well on bookings that arrive *after* the training period (ROC-AUC on
  the time-aware test set, target above 0.80 on held-out future bookings).
- Provide estimates that are calibrated, so an 40% estimate means roughly 40 in 100 such bookings cancel
  (Expected Calibration Error below 0.05 on the test set).
- Explain individual predictions and whole-model behaviour, in particular the influence of lead time and price.
- Validate every input before scoring, so the app never crashes on bad data.

**Task type.** Supervised binary classification.
**Target.** `is_canceled` (1 = canceled, 0 = kept). The class balance is 37% canceled and 63% kept.

**Features and what was excluded.** Only booking characteristics known at booking time are used.
Columns that reveal the outcome or identify records are excluded (section 4).

**Data inspection.** The raw file has 119,390 rows and 32 columns: 16 integer, 4 float and 12 text columns. Unique-value counts and five random records are saved in `reports/metrics/data_understanding.json` (produced by `scripts/00_data_understanding.py`). Examples: 2 hotels, 177 countries, 333 agent IDs, 352 company IDs.

**Dataset.** Hotel Booking Demand, 119,390 bookings from two Portuguese hotels (City Hotel and Resort
Hotel), arrivals from July 2015 to August 2017, 32 columns. See `DATA_CARD.md` for provenance and limitations.

---

## 2. Data quality audit and cleaning

Audit before and after cleaning (`reports/metrics/data_quality_before_after.json`):

| Check | Before | After |
|---|---|---|
| Rows | 119,390 | 86,419 |
| Exact duplicate rows | 31,994 | 0 |
| Bookings with 0 adults, children and babies | 180 | 0 |
| Bookings with 0 total nights | 715 | 0 |
| Negative ADR | 1 | 0 |
| Children with 0 adults (invalid combination) | 219 | 0 |
| Missing `children` | 4 | 0 (filled with 0) |
| Missing `country` | 488 | 0 (filled with "Unknown") |
| Missing `agent` / `company` | 16,340 / 112,593 | kept as `has_agent` / `has_company` flags |

Every cleaning step is logged with its reason in `reports/metrics/cleaning_log.csv`.

**Duplicates: the decision that needed the most evidence.** There is no booking ID, so identical 32-field
rows are the only available evidence of duplication. These duplicate copies have a cancellation rate of
**63%**, against **27.5%** for unique rows. In other words, the duplicates are concentrated among canceled
bookings, which is most plausibly explained by records written twice by a booking system (the data cannot confirm this). Keeping them would inflate
performance: keeping duplicates raises the test PR-AUC from 0.676 to 0.825 (section 8.3). Those gains come
from recognising repeated records, not from predicting cancellations. I keep the first copy of each distinct
booking. This is a judgment call and it is stated as an assumption everywhere it matters.

**Outliers (IQR rule, Tukey fences).** `lead_time` has 2.8% outliers after cleaning, `adr` has 2.9%. Most
of these are real long-lead bookings and high-season prices, so they are kept. One ADR value is 5,400 EUR
per night, which is clearly suspicious. The decision is:
- Keep outliers in the data, since most are plausible.
- Winsorise numeric features in the pipeline at the 0.1th and 99.9th percentiles of the *training data only*
  (`Winsorizer` in `src/features.py`). This is learned from training data and is not leakage.
- Apply `log1p` to strongly skewed features before scaling, for the linear model. Tree models are invariant to
  monotone transforms, so they need no transformation.

**Time shift.** The yearly cancellation rate rises from 20.5% (2015, July to December only) to 26.6% (2016)
and 32.0% (2017). Median ADR rises from 86 to 110 EUR. This is treated as a finding, not as noise (section 3).

---

## 3. Exploratory data analysis

Figures are in `reports/figures/`. Statistics are in `reports/metrics/eda_findings.json`.

**Univariate (03.A).** The target is imbalanced but not severely: 37% canceled (`01_target_balance.png`).
`lead_time` is right-skewed (skew 1.42) and `adr` is extremely skewed (skew 11.4, kurtosis above 1,000). The
categorical distributions are dominated by City Hotel (61% of bookings), Transient customers, and the Online
Travel Agent segment (`02`, `03`, `04`).

**Bivariate (03.B).**
- *Finding 1, lead time is the strongest numeric signal.* Cancellation rises steadily with lead time: 8.5% for
  bookings made within a week of arrival, 25.5% for 8 to 30 days, 35.1% for 91 to 180 days, and 39.7% for 181 to
  365 days (`07_cancel_rate_by_leadtime_and_adr.png`). The Pearson correlation with the target is 0.18
  (`05_correlation_heatmap.png`).
- *Finding 2, deposit type is the strongest categorical signal, and it needs care.* Bookings with a "Non Refund"
  deposit were canceled 94.7% of the time (1,038 bookings), against 26.8% for "No Deposit"
  (`08_groupby_deposit_segment.png`). This is the single most predictive category. It is known at booking time,
  so it is legitimate, but it is also a policy effect: non-refundable bookings are typically made by a specific
  kind of guest at a specific price point. The model's explanation should be read with that in mind.
- *Finding 3, price and lead time are related but distinct.* Spearman correlation between lead time and ADR is
  only 0.10. Cancellation rises from 17.7% in the
  cheapest ADR quintile to 34.5% in the most expensive one (`06_scatter_leadtime_adr.png`). This is a raw association.
  After controlling for other features, price explains much less (section 9).
- *Finding 4, customer and channel matter.* Online Travel Agent bookings are canceled at 35.5%, Direct bookings at
  14.8%. Repeat guests cancel at 8.2%, against 28.4% for first-time guests (`groupby_summaries`).

**Multivariate and quality checks (03.C).**
- Multicollinearity: VIF is at most 1.51 for every raw numeric feature (`vif_raw_numeric`). The only structural
  overlap is between weekend and week nights, which is expected and harmless for these values.
- Invalid combinations: 219 bookings with children and no adults. Removed (section 2).
- Rare categories: 157 of 178 countries each account for less than 0.5% of bookings. Together they make up 7% of
  rows. The pipeline groups them into an `infrequent` bucket, which is fitted on training data only.
- Time shift (`09_time_shift_monthly.png`): cancellation rate, median ADR and median lead time all move from year to
  year, which is why the split is time-aware.

**Insights (03.D) and their relation to feature design.** Lead time, deposit type, market segment, customer type,
parking requests and special requests are the features most worth keeping. Price is kept in two forms (raw and
per guest) because the card asks for pricing influence. The yearly trend is not used as a feature, because a model
that learns calendar years cannot be trusted to extrapolate to 2018.

---

## 4. Preprocessing and feature engineering

**Leakage.** `reservation_status` (Canceled / No-Show / Check-Out) and `reservation_status_date` are removed.
`reservation_status` determines the target exactly, so including it would produce near-perfect scores that
would be useless in production. This follows the WATCH note on the project card.

**Feature dictionary.** Every change is listed with its reason.

| Status | Feature | Reason |
|---|---|---|
| Removed | `reservation_status`, `reservation_status_date` | Leakage: reveal the outcome |
| Removed | `agent`, `company` | Identifiers with 333 and 352 levels. Replaced by the two flags below |
| Created | `has_agent`, `has_company` | Whether a booking came through an agent or company (the signal in the IDs) |
| Removed | `assigned_room_type` | Known only at check-in, not at booking time |
| Removed from model inputs | `arrival_date_year` | Used only to build date features. Excluded so the model does not learn a calendar trend it cannot extrapolate |
| Created | `arrival_month_num` | Numeric encoding of the month name |
| Created | `total_guests`, `total_nights` | Total party size and stay length |
| Created | `weekend_night_share` | Share of nights that fall on weekends (leisure vs business pattern) |
| Created | `is_family` | Party includes children or babies |
| Created | `adr_per_guest` | Price per person, comparable across party sizes |
| Created | `arrival_dayofweek`, `is_weekend_arrival` | Day-of-week effect |
| Modified | `country` | Long tail grouped into `infrequent` (min frequency 0.5%); "NaN" set to "Unknown" |
| Modified | `children` | Missing values set to 0 (4 rows) |
| Modified | `adr`, `lead_time`, and other skewed numerics | Winsorised at training quantiles, `log1p` for linear model, standardised |
| Kept | all other booking fields | Known at booking time |

**Engineered features: with versus without (CV on training data, `reports/metrics/baseline_*`).**
- Random Forest: ROC-AUC 0.7841 without, 0.7908 with (+0.007).
- HistGradientBoosting: 0.7909 without, 0.7929 with (+0.002).
- Logistic Regression: 0.8137 without, 0.8135 with (no change).

So the engineered features help the tree models, and make no difference to the linear model, which already
captures the relationships through the raw features. They are kept for the tree models and because they are more
interpretable (per-guest price, for example).

**Fit on training data only.** Every learned transform (winsorising bounds, scaler mean and variance, category
groups, one-hot levels) lives inside the scikit-learn pipeline and is fitted inside each training fold. Constant
fills (0 for children, "Unknown" for country) and the deterministic date features are the only steps applied
before the split, and they learn nothing from the data.

**Class imbalance.** Handled with `class_weight="balanced"`. No resampling was used, so no duplicated or synthetic rows enter training, and validation scores are not inflated by resampling.

---

## 4b. Data leakage audit

A dedicated audit (`scripts/09_leakage_audit.py`, evidence in `reports/metrics/leakage_audit.json`, tests in
`tests/test_leakage.py`) checks each way leakage can enter a project. Every check recomputes its evidence from the
saved files, so none of the results is a hard-coded claim.

| # | Check | Result |
|---|---|---|
| 1 | Outcome-revealing and ID columns are not model inputs | PASS. `reservation_status`, `reservation_status_date`, `agent`, `company`, `assigned_room_type`, and the target are absent from the saved model's inputs |
| 2 | Every test arrival is later than every training arrival | PASS |
| 3 | No identical booking rows in both train and test | PASS (0 rows). Duplicates are removed before the split, so none can straddle it |
| 4a | Winsorising bounds equal training-set quantiles | PASS (difference below 1e-6) |
| 4b | Scaler means equal training-set means | PASS (difference below 1e-6) |
| 4c | Encoder categories come from the training set | PASS |
| 6 | No single feature predicts the target almost perfectly (training data) | PASS. Highest single-feature ROC-AUC is 0.645 (lead time) |
| 7 | Threshold re-derived from training out-of-fold predictions matches the saved threshold | PASS (0.3333) |
| 8 | Selected model re-derived from training CV scores alone | PASS (logistic regression) |

**Known risks the audit cannot fully resolve** (these are not statistical leakage, but they matter):
- `booking_changes`, `total_of_special_requests` and `required_car_parking_spaces` are visible before arrival but can
  change after the booking. They are kept and disclosed (section 11). Whether they are truly known at the moment of
  scoring is a business question, and only the hotel can answer it.
- 15 test rows have a country that never appears in training. They are scored in the `infrequent` bucket, and the
  warning is shown in the app.

**Honest note on the test set.** The test set is not a single one-time check. It was scored several times for
reporting: once for the default-vs-tuned comparison, once for the headline metrics, and once per scenario in the
sensitivity analysis. None of these results was used to choose a model, a threshold, or a feature. Selection used
training CV scores, and the threshold used training out-of-fold predictions. The reported test numbers are still
unbiased with respect to these decisions, but they are not from a single look.

---

## 5. Model development

**Three algorithms, meaningfully different.**
1. **Logistic Regression**: linear, fully transparent, the most stable under distribution shift.
2. **Random Forest**: bagged decision trees, captures interactions, stable to outliers.
3. **HistGradientBoosting**: boosted trees, usually the strongest on tabular data, fast on 86k rows.

All three share the same feature definitions and preprocessing recipe for a fair comparison.

**Validation design.** The split is time-aware. The final 20% of arrivals (from 2017-05-03) is the test set. Inside
the training data, validation uses `TimeSeriesSplit` with 5 expanding-window folds, so each fold is validated on
bookings that come after the bookings it was trained on. Random k-fold would validate on bookings from the same
months as training and overstate performance (section 8.3).

**Default baselines (CV on training data, mean over 5 folds).**

| Model | ROC-AUC | PR-AUC | F1 @0.5 | Precision | Recall | Fit (s) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8135 | 0.6254 | 0.600 | 0.549 | 0.668 | 0.7 |
| Random Forest | 0.7908 | 0.6101 | 0.389 | 0.747 | 0.274 | 8.3 |
| HistGradientBoosting | 0.7929 | 0.6113 | 0.504 | 0.624 | 0.447 | 5.1 |

The F1 at threshold 0.5 is low for the tree models because their class-weighted scores sit well below 0.5 for most
bookings. This is a threshold effect, not a ranking problem, which is why ROC-AUC and PR-AUC are used for selection
and the threshold is chosen separately (section 8).

**Tuning.** Random search with a fixed seed, evaluated with the same time-aware CV, selected by ROC-AUC.

| Model | Search space | Candidates | Best CV ROC-AUC | Best parameters |
|---|---|---|---|---|
| Logistic Regression | C (log-uniform 1e-3 to 10) | 15 | **0.8184** | C = 0.0017 |
| Random Forest | max_depth, min_samples_leaf, max_features | 12 | 0.8006 | max_depth 8, min_samples_leaf 1, max_features sqrt |
| HistGradientBoosting | learning_rate, max_leaf_nodes, min_samples_leaf, l2, max_iter | 16 | 0.7952 | lr 0.072, 15 leaves, min leaf 100, l2 1.38, 300 iterations |

The search space for HistGradientBoosting was narrowed after one trial, which was too slow on the single CPU
available. The partial run with the wider space was discarded and the search was restarted, so the saved record contains only trials from the final space. This is noted for honesty. Tuning gains are small for Logistic Regression (+0.005) and moderate for Random Forest (+0.010)
and HistGradientBoosting (+0.002 over default).

**Model selection.** The selected model is **Logistic Regression (tuned)**, because it has the highest tuned CV
ROC-AUC. This decision was made before the test set was used. The selection rule is in
`reports/metrics/final_test_results.json`.

---

## 6. Evaluation on the untouched test set

The test set (17,324 bookings arriving from 2017-05-03) was used for reporting only. It did not influence any model, threshold or feature choice (see the honest note in section 4b).

**Default versus tuned, all three models** (`14_model_comparison_test.png`):

| Model | Variant | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Logistic Regression | default | 0.8122 | 0.6847 | 0.699 | 0.545 | 0.828 | 0.657 |
| Logistic Regression | **tuned (selected)** | 0.8084 | 0.6758 | 0.698 | 0.544 | 0.826 | 0.656 |
| Random Forest | default | 0.8052 | 0.6599 | 0.739 | 0.692 | 0.452 | 0.546 |
| Random Forest | tuned | 0.8103 | 0.6726 | 0.674 | 0.518 | 0.890 | 0.655 |
| HistGradientBoosting | default | 0.8053 | 0.6699 | 0.737 | 0.617 | 0.644 | 0.630 |
| HistGradientBoosting | tuned | 0.8146 | 0.6788 | 0.738 | 0.614 | 0.664 | 0.638 |

Honest reading: on the test set the tuned HistGradientBoosting has the highest ROC-AUC (0.8146) and the tuned
Logistic Regression is slightly lower (0.8084). The gap is 0.006, well within the fold-to-fold spread seen in CV.
The model was selected on CV, as planned, and the choice is not revised after seeing the test set. The Logistic
Regression also has the simplest explanations and the most stable behaviour under time shift, which is why it was
kept. HistGradientBoosting is the first alternative to try when the data is refreshed.

**Final model (selected, calibrated, threshold chosen on training data).**

| Metric | Raw score, threshold 0.5 | Calibrated probability, threshold 0.333 |
|---|---|---|
| ROC-AUC | 0.8084 | 0.8081 |
| PR-AUC | 0.6758 | 0.6648 |
| Accuracy | 0.698 | 0.713 |
| Precision | 0.544 | 0.563 |
| Recall | 0.826 | 0.787 |
| F1 | 0.656 | 0.656 |

Confusion matrix at the chosen threshold (`13_confusion_matrix.png`): 12,351 correct, 3,688 false alarms (kept
bookings flagged), and 1,285 missed cancellations.

**Reliability (section 8.1 covers the calibration method).**

| Measure | Raw | Calibrated |
|---|---|---|
| Brier score (lower is better) | 0.193 | 0.169 |
| Expected Calibration Error | 0.152 | 0.031 |
| Mean predicted vs actual cancel rate | 0.500 vs 0.348 | 0.371 vs 0.348 |

---

## 7. Error analysis

Breakdown on the test set (`reports/metrics/error_analysis.json`, `15_error_analysis.png`):

- **By lead time.** Accuracy is 87% for bookings made within a week and 92% beyond a year, and lowest (66 to 71%)
  for 31 to 365 days. The model over-predicts cancellation for 91 to 180 days (predicted 64% vs actual 38%) and
  for 181 to 365 days (predicted 64% vs actual 45%).
- **By market segment.** The largest group, Online TA (11,634 bookings), has accuracy 65%, with a false-alarm rate of
  28%. It is over-predicted: 62% predicted vs 42% actual. Complementary (0.01 predicted vs 0.15 actual) and Aviation
  bookings are under-predicted, but they are small groups.
- **By hotel.** City Hotel is over-predicted (54% vs 35%), Resort Hotel only slightly (39% vs 34%). Accuracy is 67%
  and 79% respectively.
- **By price.** The lowest-price quintile has the highest accuracy (77%) and the lowest false-alarm rate (17%). Accuracy
  is 67 to 73% across the other quintiles.
- **By deposit.** Non Refund bookings are predicted with 98% accuracy (actual 99.4% cancelled), and No Deposit
  bookings are the hardest group (71% accuracy).
- **Worst errors.** The ten largest misses are all canceled bookings with No Deposit, lead times of 0 to 31 days, and
  predicted probabilities below 1%. Short-notice cancellations of this kind are hard to anticipate from booking
  characteristics alone.

**Interpretation.** Errors are concentrated in the no-deposit, online-agent, long-lead segments. These are the
bookings where cancellation is most uncertain, and they are also where a flag causes the most unnecessary work.
Over-prediction in these segments is a direct consequence of the time shift: the training period (2015 to early
2017) has a lower cancellation rate (25.9%) than the test period (34.8%). The calibration is good overall
but poorer within segments. Per-segment calibration is not shown in the app yet and is listed as future work.

---

## 8. Reliability, calibration and decision threshold

**8.1 Calibration.** The class-weighted model's raw scores are not probabilities: their mean on the test set is 0.50
against an actual cancellation rate of 0.35, and the raw ECE is 0.152. I fitted two calibrators on out-of-fold
predictions from the *training* data only (isotonic regression and Platt scaling), and kept the one with the lower
out-of-fold Brier score (isotonic: 0.1438 vs Platt: 0.1444). After calibration the ECE on the test set is 0.031,
the mean prediction is 0.371, and the Brier score falls from 0.193 to 0.169. The reliability curve is in
`11_calibration_curve.png`. The app shows calibrated probabilities because calibration is justified by this test.
Isotonic output can be exactly 0 for the lowest-risk bookings. The app therefore displays values below 1% as "<1%".

**8.2 Threshold.** The flag threshold of 0.333 was chosen to maximise F1 on out-of-fold predictions from training data
(OOF F1 = 0.608). The F1 on the test set at that threshold is 0.656, so the choice generalised. The threshold is a
business decision. A higher value means fewer false alarms and more missed cancellations.

**8.3 Sensitivity to the two judgment calls** (`reports/metrics/sensitivity.json`, same tuned Logistic Regression throughout):

| Scenario | Test cancel rate | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|
| Drop duplicates, time-aware split (**main choice**) | 0.348 | 0.808 | 0.676 | 0.193 |
| Drop duplicates, random stratified split | 0.277 | 0.847 | 0.676 | 0.165 |
| Keep duplicates, time-aware split | 0.409 | 0.858 | 0.825 | 0.154 |
| Keep duplicates, random split | 0.373 | 0.898 | 0.863 | 0.129 |

Two conclusions follow. First, a random split overstates ROC-AUC by about 0.04 and hides the time shift, because the
test cancellation rate under a random split matches the training rate by construction. Second, keeping duplicates
inflates PR-AUC from 0.68 to 0.83 or higher. This is what memorising repeated records looks like, and it is why the
deduplicated, time-aware setup was chosen.

---

## 9. Explainable AI (SHAP)

Method: exact SHAP values for the selected linear model (`LinearExplainer`, background of 800 training bookings,
explained on 2,000 test bookings). The explanations are in log-odds of the raw score. Cross-check: TreeExplainer on
the tuned HistGradientBoosting (`reports/metrics/xai_summary.json`).

**Global behaviour (`16_shap_global_bar.png`, `17_shap_beeswarm.png`).** Top features by mean |SHAP|:
1. Lead time (0.63), with longer lead time raising predicted risk. SHAP and the feature value have correlation 1.0
   for the linear model, so the effect is monotone, as expected for a linear model.
2. Special requests (0.51), where more requests lower risk. Guests who make requests are committed to their stay.
3. Parking spaces requested (0.50), where more parking lowers risk.
4. Guest country = Portugal (0.48). Portuguese guests raise predicted risk.
5. Market segment Online TA (0.38) raises risk, while Offline TA/TO (0.17) lowers it.
6. Booking changes (0.15) and previous non-cancelled bookings (0.12), both lowering risk. Repeat-guest status also lowers it.

**Lead time and pricing influence (the card's focus; `18_shap_dependence_leadtime_adr.png`).** The effects are
measured between the 10th and 90th percentile of each feature (`xai_summary.json`):
- **Lead time** is the strongest continuous driver. Moving from 5 days (p10) to 255 days (p90) changes the
  log-odds by **+1.64**. Starting from a 35% baseline, this roughly moves the predicted risk from 35% to 70%
  (approximate, holding other features fixed).
- **Price per night (ADR)** has almost no independent effect in the model: **+0.013** log-odds between 83 and 215 EUR.
- **Price per guest** has a modest effect: **+0.15** log-odds between 43 and 110 EUR per guest, which is about
  3 percentage points at a 35% baseline.

This corrects a first impression from the EDA. Cancellation does rise across price quintiles (17.7% to 34.5%), but
most of that gap is shared with lead time, party size and market segment. Once those are controlled for, price
matters much less than lead time. The card asks for an explanation of pricing influence, and the honest answer is
that price matters mainly through price per guest, and only modestly. Both price features are kept so that the
app can show this.

**Model agreement.** The two models agree on the overall importance ranking with a Spearman correlation of 0.72 across
all features. The top features are shared: lead time, special requests, parking, country, and the Online TA segment.

**Local explanations (`19_shap_local_*.png`).** Three real test bookings were explained: a high-risk booking that was
canceled (calibrated 91%), a low-risk booking that was kept (calibrated below 1%), and a booking near the threshold
(calibrated 33%). The app produces the same kind of explanation for any booking entered.

**Bias and domain check.** The explanations are compared with domain knowledge:
- Lead time, special requests, and parking are plausible: committed, planning guests cancel less.
- Deposit type and repeat-guest history are plausible: financial commitment and past behaviour.
- **Country is a concern.** Portugal carries a large weight, raising risk for Portuguese guests. A country effect can encode nationality,
  and it can reflect the hotel's own marketing mix rather than guest behaviour. It must never be used alone to decide
  anything about an individual guest, and the app says so. Removing country would reduce performance; a fairness review
  would be needed before any operational use.

---

## 10. Application and deployment

**Streamlit app** (`app/app.py`), three tabs:
1. **Score one booking.** A form covering all model inputs. Each submission is validated by `src/schema.py` before
   scoring: required fields, numeric types, allowed ranges, invalid calendar dates (for example 30 February),
   at least one adult, at least one night, and unknown categories (a warning, not an error, since the model
   has an `infrequent` group). The result shows the calibrated probability, the risk band (HIGH RISK / WATCH / LOW RISK),
   and a SHAP bar chart explaining the individual prediction.
2. **Reservations risk dashboard.** Upload a CSV of bookings. Rows that fail validation are reported individually and
   skipped, and the rest are scored. The dashboard shows expected cancellations, the number of high-risk bookings, a
   risk histogram, average risk by segment, a table of the highest-risk bookings, and a download of the scored file.
   A sample file is provided (`data/sample_batch.csv`).
3. **About the model.** Data, validation design, and limitations.

**Consistency guard.** On start-up the app compares the feature columns stored in the saved model with those in the
schema file and refuses to run if they differ. A test also checks this.

**Tested.** 27 automated tests pass (`pytest tests`). The app was tested headlessly: it loads without errors, and a
sample booking is scored without exceptions. Invalid inputs produce the messages described above.

**Launch locally.**
```bash
pip install -r requirements.txt
streamlit run app/app.py
```

**Launch in a container (bonus).** `docker build -t hotel-risk . && docker run -p 8501:8501 hotel-risk`. The image is
defined in `Dockerfile`. It was not built in the development environment, so the first build should be checked.

**Online deployment.** Not yet performed. The project is a Git repository, and `DEPLOY.md` gives the steps for GitHub and Streamlit Community Cloud (entry point `app/app.py`). Add the resulting link to this section once deployed: `https://<your-app-link>`.

**Screenshots.** Screenshots of the running app are in `reports/app_screenshots/`: the booking form, a scored booking, a validation error, the batch dashboard and the About tab.

---

## 11. Limitations and responsible use

- **Two hotels, two years, Portugal-based data.** Results may not transfer to other markets.
- **Time shift.** Cancellation behaviour and prices move over time. The model should be retrained and recalibrated
  periodically. Monitoring should compare predicted and observed cancellation rates by month.
- **Calibration is good overall but not uniform.** Over-prediction in Online TA and City Hotel segments is visible in
  section 7. The app's explanations let staff see the drivers, but the probabilities for those segments should be
  read with care.
- **Features known at booking time only.** `booking_changes`, `total_of_special_requests`, and `required_car_parking_spaces`
  can change after the booking. The model reads them as they stand when scored, so a booking scored earlier may have a
  different risk later.
- **Duplicates.** Dropping duplicates is an assumption. Section 8.3 quantifies its effect.
- **Country.** A strong predictor with a fairness risk (section 9).
- **Not a decision-maker.** Use the output to prioritise attention. Do not use it to refuse or penalise a guest.

---

## 12. Final submission checklist

| Requirement | Where |
|---|---|
| Organized source code | `src/`, `scripts/`, `app/`, `tests/` |
| Data leakage audit | section 4b, `scripts/09_leakage_audit.py`, `tests/test_leakage.py` |
| Dataset provenance | `DATA_CARD.md` |
| Environment / dependencies | `requirements.txt`, `Dockerfile` |
| Written workflow (objectives, EDA findings, cleaning and feature choices) | this report, sections 1 to 4 |
| Baseline vs tuned comparison | sections 5 and 6, `reports/metrics/` |
| Error analysis, reliability, XAI findings | sections 7, 8, 9 |
| Saved model | `models/risk_model.joblib` (pipeline + calibrator + threshold) |
| Working app | `app/app.py` (run locally or via Docker) |
| Deployment link or launch guide | launch guide in section 10, `README.md`, and `DEPLOY.md`. Link pending deployment |
| Short demo | `reports/demo_walkthrough.mp4` (25 s screenshot walkthrough, no narration) and the 3-minute script in `README.md`. A narrated screen recording is still recommended |

**Bonus items delivered:** Docker container, batch dashboard with CSV upload, calibration with reliability analysis,
sensitivity analysis of two judgment calls, a model cross-check with a second algorithm, automated tests (27), a data-leakage audit, a
reproduction script.
