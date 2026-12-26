# Explainable Machine Learning for Diabetes Prediction and HbA1c Estimation

I built this benchmark to see how well routine, non-glycemic measurements predict diabetes status and HbA1c, and how much the HbA1c result depends on the way I split the data. Across ten split seeds, my overall paired RMSE difference was **+0.011 HbA1c percentage points** (patient-grouped minus row-stratified, 95% two-way bootstrap CI **[−0.017, +0.042]**). Every cumulative interval from five through ten seeds includes zero. [Ten-seed stability results](results/tables/ten_seed_overall_stability.csv)

## Reproduce my run

1. With Python 3.10 or newer, run `python -m pip install -r requirements.txt` from this directory.
2. Download `Dataset of Diabetes .csv` from Mendeley Data, rename it to `IPDD.csv`, and place it in `data/raw/`. [Version 1 dataset](https://doi.org/10.17632/wj9rwkp9c2.1) · [Publisher’s CSV download](https://data.mendeley.com/datasets/wj9rwkp9c2/1/files/2eb60cac-96b8-46ea-b971-6415e972afc9/file_download)
3. Run `jupyter notebook ipdd_benchmark.ipynb` and choose **Restart Kernel and Run All Cells**. The full CPU run reproduces my classification and regression benchmarks and the HbA1c split-seed checks. Each additional seed runs five patient-grouped and five row-stratified hold-outs with nested tuning. The [original CSV exports](results/original/) are the frozen comparison inputs. [Executed notebook](ipdd_benchmark.ipynb)

Rashid, Ahlam (2020). *Diabetes Dataset*, Version 1. Mendeley Data. The dataset record lists the Creative Commons Attribution 4.0 International license. The archive supplies the source via the publisher’s download. [Dataset and license](https://doi.org/10.17632/wj9rwkp9c2.1)

## Split and leakage controls

I removed 174 exact duplicates after setting the identifiers aside, leaving 826 rows. I use each fold of a seeded, five-way stratified group split as a hold-out in turn. My first grouped split had 661 training rows and 165 test rows, covering 651 and 148 published patient numbers, respectively. The test rows included 19 non-diabetic, 8 pre-diabetic, and 138 diabetic observations. [Cleaning audit](results/tables/data_cleaning.csv) · [Split support](results/tables/split_support.csv) · [Split audit](results/tables/split_audit.csv)

I keep rows with the same published patient number together in the grouped hold-outs, outer folds, and tuning folds, including the final search. My group audit found zero overlapping patient numbers in those five hold-outs and the grouped CV partitions. In the original row-level hold-out, five test rows shared three patient numbers with training. [Grouped CV audit](results/tables/repeated_cv_group_audit.csv) · [Original split audit](results/original/split_audit.csv)

I leave CLASS and HbA1c out of the primary features for both tasks. I use CLASS to stratify the splits and as the outcome for diabetes-status prediction. I fit preprocessing and any class weights on training folds, then pick the model with the best mean outer-CV score. In my HbA1c ablation I add HbA1c to the classifier and keep its final hyperparameters fixed. [Outer fold scores](results/tables/outer_fold_scores.csv) · [Tuning trials](results/tables/optuna_trials.csv) · [Final parameters](results/tables/final_models.csv)

## My ten-seed split check

After the first five seeds, I chose 173, 211, 251, 307, and 353 before scoring them. For each seed, I ran both protocols with five hold-outs, five outer folds, three inner folds, and the same 30-trial tuning budget. I selected and retuned the model within each hold-out’s training data, kept the estimator and Optuna seed fixed at 42, and confirmed zero patient-number overlap in every grouped hold-out and CV fold. [New split audits](results/tables/split_seed_173_audit.csv) · [All ten paired predictions](results/tables/ten_seed_paired_predictions.csv)

| Seeds | Grouped minus row RMSE | 95% two-way bootstrap CI | Width |
| ---: | ---: | --- | ---: |
| 5 | +0.006 | [−0.032, +0.045] | 0.076 |
| 6 | +0.018 | [−0.022, +0.063] | 0.085 |
| 7 | +0.016 | [−0.019, +0.055] | 0.075 |
| 8 | +0.013 | [−0.020, +0.051] | 0.070 |
| 9 | +0.013 | [−0.017, +0.048] | 0.065 |
| 10 | +0.011 | [−0.017, +0.042] | 0.060 |

I found an overall paired difference of **+0.011 HbA1c percentage points** (patient-grouped minus row-stratified), with a **95% two-way bootstrap interval of [−0.017, +0.042]**. The estimate moved from +0.006 at five seeds to +0.011 at ten, and the interval width changed from 0.076 to 0.060 percentage points. The last added seed moved the estimate by −0.003 and the larger endpoint movement was 0.005. The interval widened at six seeds, then narrowed with each later addition. Across additions eight through ten, the point estimate moved by at most 0.003 and the larger interval-endpoint movement was at most 0.0053 percentage points. I see less movement in those later additions, but ten splits of one cohort do not establish convergence. All six cumulative intervals include zero. When I left out one of the ten seeds at a time, the estimate ranged from +0.003 to +0.016; all ten intervals included zero. These are repeated partitions of the same cohort. The interval conditions on the fitted predictions and treats the observed split seeds as a small empirical sample of split variability.

I calculated each cumulative point estimate as the equal-weighted mean of the included seeds’ pooled out-of-fold RMSE differences. For each of 50,000 bootstrap draws, I resampled the same 799 patient-number groups across the selected seeds, resampled split seeds, and recalculated both RMSEs with the two predictions paired on each row. The seed-specific intervals use 20,000 paired patient-group draws. [Cumulative results](results/tables/ten_seed_overall_stability.csv) · [Leave-one-seed-out check](results/tables/ten_seed_leave_one_seed_out.csv)

| New seed | Row RMSE | Grouped RMSE | Difference | Patient-bootstrap 95% CI |
| ---: | ---: | ---: | ---: | --- |
| 173 | 1.830 | 1.910 | +0.080 | [+0.028, +0.137] |
| 211 | 1.887 | 1.889 | +0.002 | [−0.039, +0.043] |
| 251 | 1.910 | 1.904 | −0.006 | [−0.051, +0.041] |
| 307 | 1.885 | 1.900 | +0.015 | [−0.030, +0.060] |
| 353 | 1.884 | 1.871 | −0.013 | [−0.054, +0.028] |

All RMSE values are in HbA1c percentage points. I kept the earlier five-seed outputs as a separate snapshot. [All ten seed-specific results](results/tables/ten_seed_paired_rmse.csv) · [Five-seed results](results/tables/overall_paired_rmse_stability.csv)

### How the first five seeds looked

I first added seeds 101 and 137 to the original three. My five-seed difference was **+0.006** with a 95% interval of **[−0.032, +0.045]**. The interval width fell from 0.091 at three seeds to 0.076 at five. [Earlier cumulative estimates](results/tables/overall_paired_rmse_stability.csv) · [Earlier leave-one-seed-out check](results/tables/overall_paired_rmse_leave_one_seed_out.csv)

## My first three-seed estimate

Across seeds 11, 42, and 73, I averaged the pooled RMSE differences with equal weight. I got **−0.008 HbA1c percentage points** for patient grouping minus row stratification, with a **95% interval of [−0.055, +0.037]**. The average per-seed pooled RMSEs were 1.894 for row stratification and 1.886 for patient grouping. [Overall bootstrap summary](results/tables/overall_paired_rmse_bootstrap.csv)

In each of my 50,000 draws I resample 799 patient-number groups and three seeds with replacement. I use the same sampled patient groups across the sampled seeds, keeping all their rows and both predictions together. I recalculate row-weighted RMSE for each seed and average the paired differences. The interval conditions on the saved predictions, and three seeds give me limited information about other splits. [Paired predictions](results/tables/split_seed_paired_predictions.csv)

## How I set up the first three split seeds

I started with seed 42, then chose 11 and 73 before looking at the results. For each additional seed I rebuilt the hold-out, outer-CV, and tuning folds and selected and retuned the HbA1c model for each hold-out. I kept the preprocessing, search spaces, 30-trial budget, and model, Optuna, and bootstrap seeds fixed. [Training-only model rankings](results/tables/split_seed_outer_cv.csv) · [Group-overlap audit](results/tables/split_seed_cv_audit.csv)

| Split seed | Row-stratified RMSE | Patient-grouped RMSE | Grouped minus row | Paired patient-level 95% CI |
| --- | ---: | ---: | ---: | --- |
| 11 | 1.876 | 1.900 | +0.024 | [-0.018, +0.068] |
| 42 | 1.884 | 1.871 | -0.013 | [-0.062, +0.036] |
| 73 | 1.921 | 1.886 | -0.036 | [-0.081, +0.008] |

I report RMSE in HbA1c percentage points. For each seed I kept predictions paired by row and resampled whole patient-number groups. I saw the direction of the difference change, and every interval included zero. These intervals condition on the fitted models and folds, and they reuse the same patients across seeds. [Seed-specific bootstrap summaries](results/tables/split_seed_paired_rmse.csv) · [Paired predictions](results/tables/split_seed_paired_predictions.csv) · [Hold-out RMSEs for the additional seeds](results/tables/split_seed_holdout_rmse.csv)

![Paired RMSE differences with patient-level confidence intervals by split seed](results/figures/split_seed_paired_rmse.png)

## Paired out-of-fold RMSE comparison

I refit each selected model on its split’s training rows with the saved hyperparameters and checked that I reproduced all ten archived split RMSEs. I then paired each row’s two out-of-fold predictions. Each of the 826 cleaned rows contributed one prediction per protocol.

| Quantity | HbA1c percentage points |
| --- | ---: |
| Row-stratified pooled RMSE | 1.884 |
| Patient-grouped pooled RMSE | 1.871 |
| Grouped minus row-stratified | -0.013 |
| 95% paired patient-level bootstrap CI | [-0.062, +0.036] |

I drew 20,000 samples of the 799 published patient-number groups with replacement. I kept both predictions for every sampled row and recomputed the row-weighted RMSEs before subtracting. The interval includes zero and conditions on the fitted predictions and fixed splits. [Paired predictions with anonymous cluster codes](results/tables/paired_oof_hba1c_predictions.csv) · [Bootstrap summary](results/tables/paired_oof_rmse_bootstrap.csv)

## Row-stratified versus patient-grouped RMSE

I gave both protocols five disjoint hold-outs, with every cleaned row scored once. I stratified both designs on CLASS and used the same candidates, fold-local preprocessing, search spaces, and selection rules. For the row-level protocol I kept the original five outer folds, three inner folds, and 30 Optuna trials per tuned model per outer fold, with another 30 trials for final tuning of the selected tree model. [Row-level model rankings](results/tables/row_repeated_outer_cv.csv) · [Grouped model rankings](results/tables/repeated_outer_cv.csv) · [Row-level tuning history](results/tables/row_repeated_optuna_trials.csv)

| Protocol | Hold-outs | Mean RMSE ± SD | Median | Range | Pooled out-of-fold RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Row-stratified | 5 | 1.883 ± 0.053 | 1.879 | 1.803–1.938 | 1.884 |
| Patient-grouped | 5 | 1.870 ± 0.073 | 1.880 | 1.781–1.940 | 1.871 |

At seed 42, I found a grouped-minus-row difference of **−0.013 percentage points**, both for the mean across splits and for the pooled predictions when rounded to three decimals. My original single hold-out RMSE of 2.242 was higher than all ten of these estimates. [Distribution summary](results/tables/row_vs_grouped_rmse_summary.csv) · [Original single hold-out](results/original/holdout_metrics.csv)

![All five split RMSEs and the mean for each protocol](results/figures/row_vs_grouped_rmse.png)

| Protocol | Split | Selected HbA1c model | RMSE | Within-split 95% CI |
| --- | ---: | --- | ---: | --- |
| Row-stratified | 1 | Random Forest | 1.922 | [1.665, 2.204] |
| Row-stratified | 2 | Random Forest | 1.873 | [1.609, 2.143] |
| Row-stratified | 3 | XGBoost | 1.803 | [1.590, 2.016] |
| Row-stratified | 4 | Random Forest | 1.879 | [1.656, 2.097] |
| Row-stratified | 5 | XGBoost | 1.938 | [1.653, 2.224] |
| Patient-grouped | 1 | Random Forest | 1.938 | [1.687, 2.220] |
| Patient-grouped | 2 | Random Forest | 1.940 | [1.697, 2.191] |
| Patient-grouped | 3 | Random Forest | 1.880 | [1.660, 2.095] |
| Patient-grouped | 4 | Random Forest | 1.781 | [1.554, 2.014] |
| Patient-grouped | 5 | Random Forest | 1.808 | [1.567, 2.040] |

I use split numbers to identify folds within a protocol. The training sets overlap, so I read these as descriptive comparisons within the IPDD cohort. The intervals condition on the fitted models and quantify within-split uncertainty. I resample rows for the row protocol and patient-number groups for the grouped protocol. [Per-split RMSE and intervals](results/tables/row_vs_grouped_rmse_by_split.csv)

In my row-level audit I found two to six shared patient numbers per split, affecting 38 of 826 held-out row evaluations. I found zero shared patient numbers in the grouped hold-outs and grouped CV. [Row-level hold-out audit](results/tables/row_repeated_split_audit.csv) · [Row-level CV audit](results/tables/row_repeated_cv_audit.csv) · [Grouped hold-out audit](results/tables/repeated_split_audit.csv)

[All row-level hold-out scores](results/tables/row_repeated_holdout_metrics.csv) · [Row-level HbA1c ablations](results/tables/row_repeated_hba1c_ablation.csv) · [Row-level selected models](results/tables/row_repeated_final_models.csv)

## Stability across grouped hold-outs

I held out each of the 799 published patient numbers once across five grouped splits. The training sets overlap, and I select and tune a model separately for each split. The first split reproduces the earlier grouped RMSE of 1.938. My audit found zero patient-number overlap across all 115 CV partitions, including final tuning. [Hold-out audit](results/tables/repeated_split_audit.csv) · [Cross-validation audit](results/tables/repeated_cv_group_audit.csv)

| Grouped split | Hold-out rows | Patient numbers | HbA1c model | RMSE [95% CI] | Δ from 2.242 | Diabetes status model | Macro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 165 | 148 | Random Forest | 1.938 [1.687, 2.220] | -0.304 | XGBoost | 0.792 |
| 2 | 165 | 162 | Random Forest | 1.940 [1.697, 2.191] | -0.302 | XGBoost | 0.835 |
| 3 | 166 | 163 | Random Forest | 1.880 [1.660, 2.095] | -0.362 | XGBoost | 0.688 |
| 4 | 165 | 163 | Random Forest | 1.781 [1.554, 2.014] | -0.460 | XGBoost | 0.684 |
| 5 | 165 | 163 | Random Forest | 1.808 [1.567, 2.040] | -0.433 | XGBoost | 0.666 |

I got a mean hold-out RMSE of **1.870 ± 0.073** (mean ± sample SD). Combining the squared errors across 826 held-out rows before taking the square root gave me a pooled RMSE of **1.871**. For the per-split intervals I resampled whole patient-number groups. I kept the original single-split score as a reference from a different hold-out. [Per-split RMSE](results/tables/repeated_rmse_comparison.csv) · [RMSE summary](results/tables/repeated_rmse_summary.csv)

[All hold-out metrics and intervals](results/tables/repeated_holdout_metrics.csv) · [Outer-CV model rankings](results/tables/repeated_outer_cv.csv) · [Selected models and parameters](results/tables/repeated_final_models.csv) · [Tuning history](results/tables/repeated_optuna_trials.csv) · [HbA1c ablation](results/tables/repeated_hba1c_ablation.csv)

## Original versus the first grouped hold-out

I chose each protocol’s winner with outer CV and report grouped minus original. Since the runs used different test rows, I read the differences as a comparison of the two runs. I resampled rows for the original intervals and whole patient-number groups for the grouped intervals. [Hold-out comparison CSV](results/tables/original_vs_grouped_holdout.csv) · [Bootstrap audit](results/tables/bootstrap_audit.csv)

| Held-out metric | Original winner | Original estimate [95% CI] | Grouped winner | Grouped estimate [95% CI] | Change |
| --- | --- | --- | --- | --- | --- |
| Diabetes status macro-F1 | XGBoost | 0.765 [0.617, 0.884] | XGBoost | 0.792 [0.645, 0.903] | +0.027 |
| HbA1c RMSE (percentage points) | Random Forest | 2.242 [1.966, 2.516] | Random Forest | 1.938 [1.687, 2.220] | -0.304 |

When I added HbA1c to the grouped classifier, macro-F1 rose from 0.792 to 0.949, a paired gain of +0.156 (95% CI [+0.051, +0.294]). In my original run it rose from 0.765 to 0.979. [Grouped ablation](results/tables/hba1c_ablation.csv) · [Original ablation](results/original/hba1c_ablation.csv)

### Nested cross-validation

I report the mean and sample SD across outer folds. My dummy baselines use the most-frequent class and the mean HbA1c. [Outer-CV comparison CSV](results/tables/original_vs_grouped_outer_cv.csv)

| Task | Model | Selection metric | Original outer CV | Grouped outer CV | Mean change |
| --- | --- | --- | --- | --- | --- |
| A | XGBoost | Macro-F1 | 0.707 ± 0.065 (winner) | 0.711 ± 0.069 (winner) | +0.004 |
| A | Random Forest | Macro-F1 | 0.674 ± 0.073 | 0.678 ± 0.092 | +0.004 |
| A | Logistic Regression | Macro-F1 | 0.638 ± 0.060 | 0.648 ± 0.030 | +0.010 |
| A | Dummy | Macro-F1 | 0.303 ± 0.001 | 0.303 ± 0.001 | +0.000 |
| B | Random Forest | RMSE | 1.766 ± 0.116 (winner) | 1.943 ± 0.093 (winner) | +0.177 |
| B | XGBoost | RMSE | 1.770 ± 0.101 | 1.962 ± 0.037 | +0.192 |
| B | Ridge | RMSE | 2.089 ± 0.071 | 2.161 ± 0.127 | +0.072 |
| B | Dummy | RMSE | 2.542 ± 0.094 | 2.581 ± 0.164 | +0.039 |

### Grouped hold-out details

I report RMSE and MAE in HbA1c percentage points. The support columns count rows for each published class label. [All grouped hold-out metrics](results/tables/holdout_metrics.csv)

| Task | Model | Metric | Hold-out | 95% CI | N / P / Y |
| --- | --- | --- | --- | --- | --- |
| A | XGBoost | Macro-F1 | 0.792 | [0.645, 0.903] | 19 / 8 / 138 |
| A | XGBoost | Accuracy | 0.939 | [0.901, 0.973] | 19 / 8 / 138 |
| A | XGBoost | Balanced accuracy | 0.789 | [0.658, 0.916] | 19 / 8 / 138 |
| A | XGBoost | N F1 | 0.872 | [0.733, 0.963] | 19 / 8 / 138 |
| A | XGBoost | P F1 | 0.533 | [0.154, 0.800] | 19 / 8 / 138 |
| A | XGBoost | Y F1 | 0.971 | [0.949, 0.989] | 19 / 8 / 138 |
| A + HbA1c | XGBoost | Macro-F1 | 0.949 | [0.873, 0.992] | 19 / 8 / 138 |
| B | Random Forest | RMSE | 1.938 | [1.687, 2.220] | 19 / 8 / 138 |
| B | Random Forest | MAE | 1.522 | [1.339, 1.730] | 19 / 8 / 138 |
| B | Random Forest | R² | 0.469 | [0.336, 0.574] | 19 / 8 / 138 |

[Normalized confusion matrix](results/figures/task_a_confusion.png) · [Predicted versus actual HbA1c](results/figures/task_b_predicted_vs_actual.png) · [Lipid formula audit](results/tables/lipid_formula_checks.csv)

## SHAP and permutation importance

On my first grouped hold-out, Spearman agreement between mean absolute SHAP and permutation importance was **0.864** for classification and **0.859** for regression. I use the global Task A bar to summarize all outputs, then focus the beeswarm and waterfall on class Y. Permuting a ratio or one of its inputs can disrupt their usual relationship, so I interpret the ranks with that in mind. [Grouped rank agreement](results/tables/importance_agreement.csv) · [Task A importances](results/tables/task_a_importance.csv) · [Task B importances](results/tables/task_b_importance.csv)

| Task | Global SHAP | Beeswarm | Local example |
| --- | --- | --- | --- |
| Diabetes status | [Bar](results/figures/task_a_shap_bar.png) | [Class Y](results/figures/task_a_shap_beeswarm.png) | [Correctly predicted Y](results/figures/task_a_shap_waterfall.png) |
| HbA1c | [Bar](results/figures/task_b_shap_bar.png) | [HbA1c](results/figures/task_b_shap_beeswarm.png) | — |

## Limitations

- I group identical published patient numbers together. The data can reuse the same number, and I have no way to match different numbers that might belong to the same person. The largest group in my first grouped hold-out had 18 rows. [Split audit](results/tables/split_audit.csv)
- I used the released cohort from Medical City Hospital and the specialized endocrinology and diabetes center at Al-Kindy Teaching Hospital. My hold-out has few pre-diabetic examples. External validation is outside the scope of this project. [Dataset description](https://doi.org/10.17632/wj9rwkp9c2.1) · [Split support](results/tables/split_support.csv)
- I predict HbA1c from indirect measurements taken at roughly the same time and keep all the preselected features. I infer lipid units for the secondary formula check because the CSV omits them. My benchmark is for research and education. [Test metrics](results/tables/holdout_metrics.csv) · [Lipid formula checks](results/tables/lipid_formula_checks.csv)
