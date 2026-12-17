# Hotel Cancellation Risk Manager: Project Report

- Omar Hossam Mohamed | ID 692400290 | Group G1
- Moaz Mohamed Abdelrahman | ID 692400231 | Group G1
- Seif Alaa Eldin Khaled | ID 692400291 | Group G1
- Mostafa Ahmed Ali | ID 692400295 | Group G1
- Ahmed Abdelrahman | ID 692400223 | Group G1

## 1. Problem definition and data understanding

**Problem.** Hotels lose revenue when rooms are canceled late. Reservations staff need to know which upcoming bookings are at risk so they can confirm them, send reminders or plan overbooking limits.

**Users.** Reservations and revenue-management staff. The app is a decision aid; it never cancels or rejects a booking.

**Prediction moment.** The day before arrival. The source paper states that variable values were taken as of that day, so the model is not a booking-time predictor.

**Success criteria.** ROC-AUC above 0.80 on later bookings, and Expected Calibration Error below 0.05.

**Outcome against the criteria.** ROC-AUC is **0.786**, so the first target is **not met**. ECE is **0.030**, so the second is met. An earlier version reached 0.808 with parking requests included; that feature was removed because it leaks the outcome (section 4).

**Task.** Binary classification of `is_canceled` (37% canceled in the raw data).

**Data.** Hotel Booking Demand: 119,390 rows, 32 columns (16 integer, 4 float, 12 text), two hotels in Portugal, arrivals July 2015 to August 2017. Random records, column types and unique counts are in `reports/metrics/data_understanding.json`. Source, collection method and licence (CC BY 4.0) are in `DATA_CARD.md`.

## 2. Data cleaning

| Check | Before | After |
|---|---|---|
| Rows | 119,390 | 86,419 |
| Exact duplicate rows (extra copies) | 31,994 | 0 |
| Bookings with no guests | 180 | 0 |
| Bookings with no nights | 715 | 0 |
| Negative ADR | 1 | 0 |
| Children or babies without adults | 219 | 0 |
| Missing children / country | 4 / 488 | 0 (filled with 0 / Unknown) |

Each step is logged in `reports/metrics/cleaning_log.csv`.

**Duplicates are a judgement call.** 40,165 rows belong to 8,171 groups of identical records (largest group: 180). There is no booking ID. About 42% of these rows are in the Groups market segment, so many may be real group bookings and not system errors. We keep one copy so that identical records cannot dominate training or appear on both sides of the split. Section 8 shows how much this choice changes the results.

**Outliers.** By the IQR rule, 2.8% of lead times and 2.9% of prices are outliers. Most are plausible, so they are kept and winsorised inside the pipeline using training data only.

## 3. Exploratory data analysis

All analysis uses the **training split only**, except the time-shift figure.

![01_target_balance](reports/figures/01_target_balance.png)

*What it shows:* The classes are imbalanced but not severely, so class weights are enough.

![02_univariate_numeric_hist](reports/figures/02_univariate_numeric_hist.png)

*What it shows:* Lead time, price and past cancellations are right-skewed, which motivates log transforms for the linear model.

![03_univariate_boxplots](reports/figures/03_univariate_boxplots.png)

*What it shows:* Long upper tails in lead time and price; these are winsorised, not deleted.

![04_univariate_categorical_counts](reports/figures/04_univariate_categorical_counts.png)

*What it shows:* City Hotel, Transient customers and Online Travel Agents dominate.

![05_correlation_heatmap](reports/figures/05_correlation_heatmap.png)

*What it shows:* Lead time has the largest linear correlation with cancellation (0.17). No single numeric feature is strong.

![06_scatter_leadtime_adr](reports/figures/06_scatter_leadtime_adr.png)

*What it shows:* Lead time and price are nearly unrelated (Spearman 0.07).

![07_cancel_rate_by_leadtime_and_adr](reports/figures/07_cancel_rate_by_leadtime_and_adr.png)

*What it shows:* Cancellation rises from 8.3% (0 to 7 days) to 37.0% (181 to 365 days), and from 17.7% in the cheapest price fifth to 31.9% in the most expensive.

![08_groupby_deposit_segment](reports/figures/08_groupby_deposit_segment.png)

*What it shows:* Non Refund bookings are canceled 93.7% of the time, but they are rare (861 training rows). Online Travel Agent bookings cancel at 33.8%, Direct at 13.9%.

![09_time_shift_monthly](reports/figures/09_time_shift_monthly.png)

*What it shows:* Cancellation rate, price and lead time change over time, so the split is time-aware.

![10_country_long_tail](reports/figures/10_country_long_tail.png)

*What it shows:* 147 of 167 training countries are each under 0.5% of rows and are grouped as infrequent.

**Main findings.** (1) Longer lead time goes with more cancellations. (2) Channel and segment matter. (3) Behaviour shifts over time. (4) Every one of 6,178 training bookings with a parking request was kept, which is a leakage warning.

**Multicollinearity.** VIF was checked on all numeric model inputs, including engineered ones. The maximum is 7.3 (`is_family`), with no perfect collinearity.

## 4. Preprocessing and feature engineering

| Status | Feature | Reason |
|---|---|---|
| Removed | `reservation_status`, `reservation_status_date` | Reveal the outcome |
| Removed | `required_car_parking_spaces` | No booking with a request was canceled; probably recorded at arrival |
| Removed | `arrival_date_week_number` | Almost the same information as the month |
| Removed | `assigned_room_type` | Assigned at check-in |
| Removed | `agent`, `company` | Identifiers, replaced by `has_agent`, `has_company` |
| Not an input | `arrival_date_year` | Used only to build date features |
| Created | `arrival_month_num`, `arrival_dayofweek`, `is_weekend_arrival` | Season and weekday |
| Created | `weekend_night_share`, `is_family`, `adr_per_guest` | Trip type and price per person |

`total_guests` and `total_nights` were dropped because they are exact sums of other inputs. Imputation, winsorising, log transforms, scaling and one-hot encoding are all fitted inside the pipeline on training folds only. Class imbalance is handled with class weights.

## 4b. Leakage audit

`scripts/09_leakage_audit.py` runs 10 checks and all pass. They cover forbidden columns, time order, duplicates across the split, training-only fitting, pure-outcome groups, and selection and threshold taken from training data.

**Remaining risk.** `booking_changes`, `total_of_special_requests` and `country` can change after booking. The source paper warns that hotels often learn the correct nationality only at check-in. Without `country`, test ROC-AUC falls to 0.748, so results depend noticeably on a feature that may be partly leaky.

## 5. Model development

Three algorithms: Logistic Regression (linear), Random Forest (bagging) and HistGradientBoosting (boosting). The latest 20% of arrivals (from 2017-05-03) is the test set; validation uses 5 expanding time folds.

| Model | Features | CV ROC-AUC | PR-AUC | F1 @0.5 | Precision | Recall | Fit (s) | Complexity |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | with engineered | 0.7892 | 0.5997 | 0.5820 | 0.5363 | 0.6425 | 0.7 | 78 coefficients |
| Logistic Regression | without | 0.7894 | 0.6001 | 0.5817 | 0.5367 | 0.6409 | 0.5 | 73 coefficients |
| Random Forest | with engineered | 0.7785 | 0.6078 | 0.3941 | 0.7381 | 0.2766 | 6.5 | 200 trees, 5,475,168 nodes |
| Random Forest | without | 0.7749 | 0.6017 | 0.3972 | 0.7300 | 0.2810 | 6.2 | 200 trees, 5,670,990 nodes |
| HistGradientBoosting | with engineered | 0.7626 | 0.5879 | 0.5015 | 0.5983 | 0.4476 | 4.5 | 300 trees, 18,300 nodes |
| HistGradientBoosting | without | 0.7637 | 0.5890 | 0.5035 | 0.5942 | 0.4517 | 4.0 | 300 trees, 18,300 nodes |

Engineered features make almost no difference for any model. They are kept mainly for readable explanations.

**Tuning** (random search on the same folds):

| Model | Candidates | Best CV ROC-AUC | Best parameters |
|---|---|---|---|
| Logistic Regression | 15 | 0.7966 | C=0.001707 |
| Random Forest | 12 | 0.7904 | min_samples_leaf=1, max_features=sqrt, max_depth=8 |
| HistGradientBoosting | 16 | 0.7724 | l2_regularization=1.383, learning_rate=0.07151, max_iter=300, max_leaf_nodes=15, min_samples_leaf=100 |

**Selected model: tuned Logistic Regression**, by the highest CV ROC-AUC.

## 6. Test results

| Model | Variant | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Logistic Regression | default | 0.7899 | 0.6589 | 0.6968 | 0.5457 | 0.7707 | 0.6389 |
| Logistic Regression | tuned | 0.7861 | 0.6498 | 0.6882 | 0.5357 | 0.7831 | 0.6362 |
| Random Forest | default | 0.7855 | 0.6403 | 0.7288 | 0.6756 | 0.4248 | 0.5216 |
| Random Forest | tuned | 0.7857 | 0.6454 | 0.6597 | 0.5068 | 0.8354 | 0.6309 |
| HistGradientBoosting | default | 0.7850 | 0.6495 | 0.7317 | 0.6137 | 0.6188 | 0.6162 |
| HistGradientBoosting | tuned | 0.7904 | 0.6551 | 0.7299 | 0.6063 | 0.6389 | 0.6222 |

![14_model_comparison_test](reports/figures/14_model_comparison_test.png)

*What it shows:* The models are very close. Tuned boosting is slightly ahead on the test set, but selection was fixed on CV and is not changed.

**Final model** (calibrated, threshold 0.313 chosen on training data): ROC-AUC 0.786, PR-AUC 0.640, accuracy 0.691, precision 0.539, recall 0.775, F1 0.636.

![13_confusion_matrix](reports/figures/13_confusion_matrix.png)

*What it shows:* 11,963 correct, 4,005 false alarms and 1,356 missed cancellations.

![12_roc_pr_curves](reports/figures/12_roc_pr_curves.png)

*What it shows:* Ranking quality across all thresholds, compared with the base rate.

The test set was scored more than once for reporting, and the feature set was revised after an earlier version had been evaluated on it. The parking feature was removed for a data reason, not to improve the score, but the test set is not a strictly single-use check.

## 7. Error analysis

![15_error_analysis](reports/figures/15_error_analysis.png)

*What it shows:* Errors by lead time and price.

- **Lead time.** For 91 to 180 days the model flags 66% of bookings while 38% cancel.
- **Segment.** Online TA accuracy is 62% with 30% false alarms.
- **Hotel.** City Hotel accuracy is 66%, Resort Hotel 75%.
- **Deposit.** No Deposit bookings are much harder (69% accuracy) than Non Refund (98%).
- **Worst misses.** Very short lead-time, No Deposit bookings that were canceled despite very low scores.

The training cancellation rate (25.9%) is lower than the test rate (34.8%), so behaviour changed between the two periods.

## 8. Reliability and sensitivity

Raw class-weighted scores are not probabilities (ECE 0.152). Isotonic calibration, fitted on training out-of-fold predictions, lowers ECE to 0.030 and Brier score from 0.200 to 0.177.

![11_calibration_curve](reports/figures/11_calibration_curve.png)

*What it shows:* Calibrated estimates lie much closer to the diagonal than raw scores.

| Scenario | ROC-AUC | PR-AUC |
|---|---|---|
| Main: drop duplicates, time split | 0.786 | 0.650 |
| Drop duplicates, random split | 0.827 | 0.651 |
| Keep duplicates, time split | 0.842 | 0.812 |
| Keep duplicates, random split | 0.886 | 0.852 |
| Without country, time split | 0.748 | 0.613 |

These use raw scores. A random split and kept duplicates both give more optimistic numbers.

## 9. Explainable AI (SHAP)

![16_shap_global_bar](reports/figures/16_shap_global_bar.png)

*What it shows:* Lead time, special requests, country = Portugal and the Online TA segment matter most.

![17_shap_beeswarm](reports/figures/17_shap_beeswarm.png)

*What it shows:* Longer lead time raises risk; more special requests lower it.

**Lead time and price.** Changing only lead time from 5 to 255 days raises the average calibrated risk on test bookings from about 16% to 50%. Price per night has almost no independent effect and price per guest a small one.

![18_shap_dependence_leadtime_adr](reports/figures/18_shap_dependence_leadtime_adr.png)

*What it shows:* Effect of lead time and price on the raw log-odds.

**Deposit type** is striking in the raw data but has little global influence in this model, because non-refundable bookings are rare.

**Local explanations.**

![19_shap_local_high_risk](reports/figures/19_shap_local_high_risk.png)

*What it shows:* A booking scored 90% that was canceled.

![19_shap_local_low_risk](reports/figures/19_shap_local_low_risk.png)

*What it shows:* A booking scored near 0% that was kept.

![19_shap_local_near_threshold](reports/figures/19_shap_local_near_threshold.png)

*What it shows:* A booking at the threshold.

The linear model and the boosting model rank features similarly (Spearman 0.74). SHAP describes model behaviour, not causes. The country effect can encode nationality and must not be used to judge individual guests.

## 10. Application and deployment

The Streamlit app (`app/app.py`) has a single-booking form with validation and explanation, a CSV risk dashboard, and an About tab. It rejects missing values, non-whole counts, impossible dates and out-of-range values, and warns about unseen categories and years after 2017.

Run locally: `pip install -r requirements.txt` then `streamlit run app/app.py`. The app is deployed at https://omar-hotel-cancellation-risk.streamlit.app (steps in DEPLOY.md). The Dockerfile has not been built. Screenshots are in `reports/app_screenshots/`.

## 11. Limitations

- ROC-AUC is below the 0.80 target.
- Two Portuguese hotels, 2015 to 2017; results may not transfer.
- Scores are meant for the day before arrival, which limits how early staff can act.
- Probabilities are overestimated for Online TA, City Hotel and long lead times.
- Country may be partly leaky and raises a fairness concern.
- The data file came from a public mirror of the dataset.
