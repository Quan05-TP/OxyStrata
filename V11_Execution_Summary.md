# V11 execution summary

At 30 days the winter-minus-onset deep-heat difference averaged +8.02 MJ m⁻² across eight dose-matched lakes (exact P=0.0078125). Their cumulative anoxia contrast had P=0.625. The 16-lake blind equation ranked simulated roots (ρ=0.662) but had log-R²=−0.805. It classified 67/80 signs correctly, versus 63 for the constant and 72 for depth alone. Two conflicting New Zealand cast locations remain unassigned.

## V11.1 Round-3 Rapid-Fix Verification

Round-trip replay matched every value in 750 seasonal summary rows and 9,170 paired sensitivity rows. No PDE integration was needed. The blind prediction SHA-256 is ce54b9c7152438cc59f35e47c3c94afca87cdf2d23ad4fdb8f573d8ff4f43b90.

EN has 9 pages. The root and compiled copies are byte-identical (SHA-256 254ef2dc9aa3c30502a2b93a0db4612545555717889086e8ac5db9be84813e82). Final LaTeX and BibTeX checks passed. Page PNGs are in .v11_work/.

ZH has 9 pages. The root and compiled copies are byte-identical (SHA-256 75534c465c9a0098d99e38d0e525004dd08c594532f997c610fd98375417417c). Final LaTeX and BibTeX checks passed. Page PNGs are in .v11_work/.

Both sources have the same 226 shared numeric macro uses and resolve the same 20 cited keys. All five figures have PDF and PNG outputs. The legacy Chinese main-text PDF is in legacy_archive/.

Fixed forcing gave 22/22 positive heat contrasts at each common lag. At day 30 the means were +6.87 MJ m⁻² under fixed forcing, +8.02 in the 8 primary matched pairs and +7.18 in the 7 three-window lakes. The post hoc tolerance admitted 10 pairs (heat P=0.001953125, oxygen P=0.3125).

The three largest US residuals account for 66.2% of squared log error. Lake-level sign-flip P=0.307. The observational manifest reproduces attenuation and all four frozen field targets for each of 16 basins. The roots ledger extracts the repeated bracketed roots from the archived five-dose table.

The NZ release ledger covers 931 IDs. NZ fixed-effects sensitivity uses 36 lake–hydroyears. NLA endpoint intervals cluster visits by lake. The management rule reproduces 117 algal-dark and 200 moderate-mixed targets. See both manuscripts for source and exposure definitions.

Source reconciliation. The 201 July–September natural events come from Iowa 71, Delaware 26, Georgia 6, Minnesota 39, Wisconsin 59. The staged ledger identifies Delaware and Georgia where the requested bibliography named Kansas and Missouri. Tye et al. cover Minnesota and Wisconsin. The public identifier for the staged Biwa workbook and the upstream disposition of 20 catalogue-only NZ releases remain unresolved.

Within training lakes, historical roots versus new roots gave Spearman ρ=0.570. Historical LOLO predictions versus new roots gave ρ=0.402 and log-R²=-0.287.

## Seasonal pulse experiment

Each A pulse supplied 56 °C d. Each B pulse targeted 25.0 MJ m⁻² of retained water-column heat, averaged from pulse end through four days later. All 22 lake-specific 14-day windows were disjoint. Neuchâtel used DOY 38–51 and 74–87 (density minimum 44). Lugano South used 21–34 and 57–70 (minimum 27). Nine winter minima occurred on day 1 and three on day 90, the two search boundaries. A density minimum need not indicate full overturn.

| window   |   n |   mean_MJ |   median_MJ |     q25 |    q75 |   matched |
|:---------|----:|----------:|------------:|--------:|-------:|----------:|
| August   |  22 |    24.969 |      24.959 | 24.856  | 25.07  |        21 |
| Onset    |  22 |    25.02  |      24.996 | 24.949  | 25.128 |        22 |
| Overturn |  22 |    12.634 |       5.447 |  1.8163 | 24.939 |         8 |

Matched tolerance was ±0.25 MJ m⁻². 7 lakes met the tolerance in all three windows. Figure 1 and the B rows below use these same lakes. Q is mean deep heat anomaly (MJ m⁻²) on each lag day. AVD is accumulated % hypolimnetic volume × days from the next day through that lag. Summer is June–September including days preceding August pulses.

| protocol   | window   |   n |    q7 |   q30 |   q90 |   qSummer |   avd7 |   avd30 |   avd90 |   avdSummer |
|:-----------|:---------|----:|------:|------:|------:|----------:|-------:|--------:|--------:|------------:|
| A          | Overturn |  22 |  7.01 |  5.41 |  4.69 |      4.86 |    4.4 |    16   |    51.6 |        12.4 |
| A          | Onset    |  22 | -1.74 | -1.46 | -1.15 |     -1.03 |    4.3 |    26.5 |    90.8 |        83.5 |
| A          | August   |  22 | -0.52 |  0.48 |  0.06 |      0.11 |    5.9 |    11.2 |    12.2 |        15.4 |
| B          | Overturn |   7 |  6.18 |  5.08 |  4.44 |      4.28 |    0.6 |    13.5 |    32   |       -54.2 |
| B          | Onset    |   7 | -2.31 | -2.1  | -1.7  |     -1.69 |    2.2 |    14.6 |    83.3 |        72   |
| B          | August   |   7 | -0.48 |  0.49 | -0.1  |      0.05 |    1   |     3.9 |    -2   |         5.7 |

Direct B overturn-minus-onset tests on lakes matched in those two windows

| clock   | metric          |   n |     mean |    median |         q25 |      q75 |   p_exact |
|:--------|:----------------|----:|---------:|----------:|------------:|---------:|----------:|
| lag30   | qh              |   8 |   8.0242 |   7.0958  |    3.8679   |  12.075  | 0.0078125 |
| lag30   | avd1_cumulative |   8 |  11.112  |   0       |    0        |  34.526  | 0.625     |
| lag7    | qh              |   8 |   9.4157 |  11.592   |    2.7649   |  14.677  | 0.015625  |
| lag7    | avd1_cumulative |   8 |   1.2395 |   0       |    0        |   3.6217 | 0.625     |
| lag90   | qh              |   8 |   6.9499 |   4.7525  |    3.501    |  11.137  | 0.0078125 |
| lag90   | avd1_cumulative |   8 | -10.4    |   0.24064 |   -0.029012 | 115.34   | 0.5625    |
| summer  | qh              |   8 |   6.7778 |   4.8983  |    3.1081   |  11.291  | 0.0078125 |
| summer  | avd1_cumulative |   8 | -75.038  | -45.464   | -144.64     |  19.24   | 0.46875   |

A summer deep-heat sensitivity to the Swiss lakes

| excluded   |   n |   mean |   median |     q25 |    q75 |    p_exact |
|:-----------|----:|-------:|---------:|--------:|-------:|-----------:|
| all        |  22 | 5.8986 |   2.9001 | 0.83123 | 7.105  | 4.7684e-07 |
| CH_1328    |  21 | 5.4006 |   2.8379 | 0.81915 | 4.3213 | 9.5367e-07 |
| CH_1339    |  21 | 5.1887 |   2.8379 | 0.81915 | 4.3213 | 9.5367e-07 |
| both_swiss |  20 | 4.6303 |   2.8169 | 0.81321 | 3.8076 | 1.9073e-06 |

The per-lake trial ledger records the bounded amplitudes. These protocol B cases missed tolerance

| name                       | window   |   amplitude |       qt |
|:---------------------------|:---------|------------:|---------:|
| Lake Neuchatel             | Overturn |      1.5762 | 24.711   |
| Lugano.South               | August   |      2.7266 | 25.261   |
| Odell Lake OR              | Overturn |      2.2216 | 25.272   |
| Kulovesi                   | Overturn |     16      |  0.71725 |
| Little Lac Courte Oreilles | Overturn |     16      |  4.443   |
| Detroit                    | Overturn |     12      |  1.1562  |
| Tarjanne                   | Overturn |     16      |  0.23201 |
| Lake Independence          | Overturn |     16      |  1.7415  |
| Keijärvi                   | Overturn |     16      |  2.5151  |
| Bryant Lake                | Overturn |     16      |  2.0406  |
| Vermasjärvi                | Overturn |     16      |  6.451   |
| Waconia                    | Overturn |     16      |  3.5695  |
| Upper Prior Lake           | Overturn |     16      |  2.6091  |
| Spurzem Lake               | Overturn |     16      |  1.0603  |
| Floyd                      | Overturn |     16      |  1.3608  |

## Optical elasticity

Historical OLS log threshold = 0.2661843 + 0.2616092 DO − 0.7650073 ln(depth) − 0.6048127 ln(Kd). LOLO log-R² 0.5803370. Historical Odell root 0.2236121. LOLO sign accuracy 140/154. Margin AUC 0.934149, ratio AUC 0.955556.

Training re-runs used staged NASA forcing and 96 midpoint cells. Missing roots have explicit statuses. Root stability across optical doses is distinct from agreement with the historical threshold used to train OLS.

|   Kd_fraction |   count |    mean |     std |      min |     25% |     50% |     75% |     max |
|--------------:|--------:|--------:|--------:|---------:|--------:|--------:|--------:|--------:|
|          0.25 |      21 | 0.36367 | 0.25247 | 0.0482   | 0.21264 | 0.28989 | 0.40148 | 0.956   |
|          0.5  |      20 | 0.37158 | 0.20434 | 0.042156 | 0.22932 | 0.30655 | 0.47593 | 0.7625  |
|          1    |      20 | 0.32453 | 0.17935 | 0.039181 | 0.21645 | 0.26061 | 0.39025 | 0.78364 |

|   Kd_fraction |    0.25 |     0.5 |     1.0 |
|--------------:|--------:|--------:|--------:|
|          0.25 | 1       | 0.93383 | 0.9218  |
|          0.5  | 0.93383 | 1       | 0.93083 |
|          1    | 0.9218  | 0.93083 | 1       |

Historical versus new +50% roots on 20 common lakes: Spearman 0.56992. New +50% Odell root 0.573043.

Frozen field predictions preceded all perturbations. New Zealand used PAR Kd and US lakes used Secchi-derived Kd. Counterfactual responses were simulated. The 16 held-out lakes contributed 80 pairs and 48 contested pairs. A positive sign requires ΔH17 > 0. Ties at γ = predicted threshold predict non-expansion. Both AUC scores include γ=0.

| subset    | law      |   n |   correct |   accuracy |   auc_margin |   auc_ratio |   n_positive_roots |   log_r2 |   spearman |
|:----------|:---------|----:|----------:|-----------:|-------------:|------------:|-------------------:|---------:|-----------:|
| all       | ols      |  80 |        67 |    0.8375  |      0.9136  |     0.93166 |                 16 | -0.8052  |    0.66176 |
| all       | depth    |  80 |        72 |    0.9     |      0.96518 |     0.96389 |                 16 | -0.19652 |    0.05298 |
| all       | constant |  80 |        63 |    0.7875  |      0.96422 |     0.96422 |                 16 | -0.3046  |  nan       |
| contested | ols      |  48 |        36 |    0.75    |      0.87287 |     0.85199 |                 16 | -0.8052  |    0.66176 |
| contested | depth    |  48 |        40 |    0.83333 |      0.89753 |     0.89374 |                 16 | -0.19652 |    0.05298 |
| contested | constant |  48 |        31 |    0.64583 |      0.89469 |     0.89469 |                 16 | -0.3046  |  nan       |

Differences in OLS performance relative to the two nulls

| subset    |   accuracy_gain_vs_constant |   accuracy_gain_vs_depth |   auc_margin_gain_vs_constant |   auc_margin_gain_vs_depth |   auc_ratio_gain_vs_constant |   auc_ratio_gain_vs_depth |   log_r2_gain_vs_constant |   log_r2_gain_vs_depth |
|:----------|----------------------------:|-------------------------:|------------------------------:|---------------------------:|-----------------------------:|--------------------------:|--------------------------:|-----------------------:|
| all       |                     0.05    |                -0.0625   |                     -0.050613 |                  -0.05158  |                    -0.03256  |                 -0.032237 |                   -0.5006 |               -0.60868 |
| contested |                     0.10417 |                -0.083333 |                     -0.021822 |                  -0.024668 |                    -0.042694 |                 -0.041746 |                   -0.5006 |               -0.60868 |

Baseline calibration mean absolute errors (temperature °C, oxygen mg/L, habitat m)

| hemisphere   |   ts_error |   tb_error |   ob_error |   h17_error |
|:-------------|-----------:|-----------:|-----------:|------------:|
| NH           |     2.5465 |     1.318  |     1.7521 |      6.1055 |
| SH           |     3.5496 |     4.8231 |     1.2149 |     23.863  |

Frozen field-prediction CSV SHA-256: ce54b9c7152438cc59f35e47c3c94afca87cdf2d23ad4fdb8f573d8ff4f43b90

## Field audit

New Zealand: 904 distinct profiles, 701,101 oxygen observations and 630 PAR fits. The lake-specific analysis covers 902 assigned casts, 699,882 oxygen measurements and 628 fits. Two profiles have conflicting source titles and workbook locations. Two original Okaro pressure records failed depth QC before deduplication. The accession list accounts for 931 catalogue IDs, including 20 with no staged cast summary; the duplicate ledger details the ten paired accessions; the sensitivity CSV covers all four possible assignments. The separation between median Rotoiti and Rotoma coordinates is 14.9657 km.

| assignment        | outcome   | test     |   n |        r |         p |
|:------------------|:----------|:---------|----:|---------:|----------:|
| exclude_ambiguous | do_late   | pearson  |   9 | -0.86877 | 0.0023653 |
| exclude_ambiguous | do_late   | spearman |   9 | -0.86667 | 0.0024954 |
| exclude_ambiguous | zth       | pearson  |   9 | -0.80909 | 0.0082602 |
| exclude_ambiguous | zth       | spearman |   9 | -0.75762 | 0.018041  |
| exclude_ambiguous | anox_pct  | pearson  |   9 |  0.81211 | 0.0078358 |
| exclude_ambiguous | anox_pct  | spearman |   9 |  0.8878  | 0.0013938 |

| analysis            | outcome   | predictor           |   n |   lakes |   clusters |   estimate |        lo |       hi |            p |
|:--------------------|:----------|:--------------------|----:|--------:|-----------:|-----------:|----------:|---------:|-------------:|
| FE_logit            | anoxic    | z_days_since_winter | 311 |       5 |         36 |   4.1015   |   2.8508  |  5.9009  |   2.8586e-14 |
| FE_logit            | anoxic    | z_t2m_anom_7d       | 311 |       5 |         36 |   0.90087  |   0.64685 |  1.2546  |   0.53674    |
| FE_logit            | anoxic    | water_hw            | 311 |       5 |         36 |   0.89692  |   0.30344 |  2.6511  |   0.84403    |
| FE_logit_cluster_hy | anoxic    | z_days_since_winter | 311 |       5 |         36 |   4.1015   |   2.2112  |  7.6078  |   7.5586e-06 |
| FE_logit_cluster_hy | anoxic    | z_t2m_anom_7d       | 311 |       5 |         36 |   0.90087  |   0.62664 |  1.2951  |   0.57295    |
| FE_logit_cluster_hy | anoxic    | water_hw            | 311 |       5 |         36 |   0.89692  |   0.46572 |  1.7274  |   0.74493    |
| cluster_PAF_percent | anoxic    | water_hw            | 248 |       9 |         46 |  -5.0433   | -12.075   |  1.2686  | nan          |
| cluster_PAF_percent | anoxic    | hw5_7d              | 248 |       9 |         46 |   1.2042   |  -4.4177  |  7.2425  | nan          |
| FE_logit            | hypoxic   | z_days_since_winter | 311 |       5 |         36 |   6.9242   |   4.5482  | 10.542   |   1.8219e-19 |
| FE_logit            | hypoxic   | z_t2m_anom_7d       | 311 |       5 |         36 |   1.0574   |   0.75388 |  1.4831  |   0.74643    |
| FE_logit            | hypoxic   | water_hw            | 311 |       5 |         36 |   0.79116  |   0.27003 |  2.318   |   0.66929    |
| FE_logit_cluster_hy | hypoxic   | z_days_since_winter | 311 |       5 |         36 |   6.9242   |   3.4054  | 14.079   |   9.077e-08  |
| FE_logit_cluster_hy | hypoxic   | z_t2m_anom_7d       | 311 |       5 |         36 |   1.0574   |   0.75042 |  1.49    |   0.74972    |
| FE_logit_cluster_hy | hypoxic   | water_hw            | 311 |       5 |         36 |   0.79116  |   0.39607 |  1.5803  |   0.50695    |
| cluster_PAF_percent | hypoxic   | water_hw            | 248 |       9 |         46 |  -3.5073   |  -8.726   |  0.68505 | nan          |
| cluster_PAF_percent | hypoxic   | hw5_7d              | 248 |       9 |         46 |   0.064475 |  -3.8704  |  4.176   | nan          |

Across eight finite lakes, median attenuation is 95.95661% before and after clipping, raw range 81.87095–103.40453%, clipped range 81.87095–100%.

| regime     |   n_lakes |   positive |   lake_weighted_mean |   lake_median |   positive_lake_median |   n_visits |   visit_positive |   visit_weighted_mean |   switchers |   p_fisher |
|:-----------|----------:|-----------:|---------------------:|--------------:|-----------------------:|-----------:|-----------------:|----------------------:|------------:|-----------:|
| Algal-Dark |        76 |          7 |              0.29934 |             0 |                  1.25  |         85 |                7 |               0.26765 |           6 | 0.00037625 |
| Humic-Dark |        80 |         26 |              3.2656  |             0 |                  7.625 |         85 |               26 |               3.0853  |           6 | 0.00037625 |

Thermocline OLS used 847 visits (666 lakes) and all other fitted outcomes used 910 (708 lakes). L1 used 6,112–7,782 profiles across 201, 221 and 303 lake-month strata (98, 110 and 153 lakes).

|   n |   years | predictor   |     beta |       se |          p |      r2 |   r2_within |   n_annual |   annual_spearman |   p_exact |
|----:|--------:|:------------|---------:|---------:|-----------:|--------:|------------:|-----------:|------------------:|----------:|
|  58 |      10 | zjfm        | 0.622    | 0.097809 | 0.00013142 | 0.83406 |     0.83095 |          8 |          -0.80952 |  0.021776 |
|  58 |      10 | ztsa        | 0.030983 | 0.041365 | 0.47297    | 0.83406 |     0.83095 |          8 |          -0.80952 |  0.021776 |

KU1 casts ended at 72–75 m. Mean native observations were taken at depths ≥max(65 m, terminal depth−10 m). V8 used the deepest 5 m on an interpolated 0.5 m grid and included a second station. Mashu contributed 77 JJA days in 347.

| metric               |   n |   dates |   estimate |     lo |     hi |
|:---------------------|----:|--------:|-----------:|-------:|-------:|
| spring_advance_days  | 201 |     168 |     8.7551 | 5.2063 | 12.587 |
| HW5_attributable_pct | 201 |     168 |     5.8712 | 1.4788 | 10.503 |

| feature             |     beta |        p |   n_obs |   n_lakes |
|:--------------------|---------:|---------:|--------:|----------:|
| jja_silent_anom_p5  | -0.1306  | 0.033307 |    1892 |       345 |
| mjja_silent_anom_p5 | -0.09751 | 0.060592 |    1892 |       345 |

| endpoint          |   seed | model        |   events |     auc |
|:------------------|-------:|:-------------|---------:|--------:|
| lost_cold         |     -1 | depth        |       21 | 0.77234 |
| lost_cold         |     -1 | depth_TP_TOC |       21 | 0.76327 |
| lost_cold         |     -1 | climate      |       21 | 0.54649 |
| lost_cold         |     42 | depth        |       21 | 0.79819 |
| lost_cold         |     42 | depth_TP_TOC |       21 | 0.82222 |
| lost_cold         |     42 | climate      |       21 | 0.46984 |
| lost_cold_strict2 |     -1 | depth        |       15 | 0.75886 |
| lost_cold_strict2 |     -1 | depth_TP_TOC |       15 | 0.76517 |
| lost_cold_strict2 |     -1 | climate      |       15 | 0.40931 |
| lost_cold_strict2 |     42 | depth        |       15 | 0.83243 |
| lost_cold_strict2 |     42 | depth_TP_TOC |       15 | 0.80721 |
| lost_cold_strict2 |     42 | climate      |       15 | 0.4952  |

Across 100 paired splits, median TP+TOC increment +0.009070, 2.5–97.5 percentiles [-0.019008, +0.034632].

|   kd_min | model   |   n |     auc |   tn |   fp |   fn |   tp |     fpr |     ppv |
|---------:|:--------|----:|--------:|-----:|-----:|-----:|-----:|--------:|--------:|
|     0.85 | OLI     | 102 | 0.44041 |   20 |   31 |   26 |   25 | 0.60784 | 0.44643 |
|     0.85 | S2      | 102 | 0.64264 |   32 |   19 |   19 |   32 | 0.37255 | 0.62745 |
|     0.85 | Fused   | 102 | 0.66474 |   35 |   16 |   19 |   32 | 0.31373 | 0.66667 |

The 722-lake map uses factorial c17_0. Projections use each SSP’s unmanaged 2025 midpoint. The 60% and 100% curves prescribe management efficacy. Fixed optics and the 681 North American/European lakes limit geographic inference.

## Reproduction and verification

Simstrat release asset v3.05; startup banner 3.04 + AED2. SHA-256 03682a78bf1a6bfb31140b33f91b54e527a2ae01e1616ac2b4437f0c19d4f363. Ten years of daily forcing per run, 2014 spin-up. New Zealand files lack RH; daily minimum air temperature approximates dew point. Baseline geometry and oxygen demand are uncertain, particularly in the eight New Zealand lakes.

For the V11.1 pass run v11_clean_field_archives.py, v11_report.py and plot_v11_fig1.R through plot_v11_fig5.R in order. Compile English with pdfLaTeX and Chinese with XeLaTeX, using BibTeX followed by two more engine passes for each edition.

## File inventory

New permanent files

- data/v11_biwa_annual.csv
- data/v11_biwa_audit_clean.csv
- data/v11_biwa_statistics.csv
- data/v11_china_oxygen.csv
- data/v11_cmip6.csv
- data/v11_gamma_endpoint_counts.csv
- data/v11_gamma_star_22lakes_multidose.csv
- data/v11_gamma_star_equation.csv
- data/v11_gamma_star_training_lolo.csv
- data/v11_gamma_star_unseen16_blind.csv
- data/v11_gamma_star_unseen16_diagnostic.csv
- data/v11_gamma_star_unseen16_metrics.csv
- data/v11_gamma_star_unseen16_predictions_frozen.csv
- data/v11_gamma_star_unseen16_roots.csv
- data/v11_global_map.csv
- data/v11_l1_strata.csv
- data/v11_mashu.csv
- data/v11_nla_hurdle_clean.csv
- data/v11_nla_ols.csv
- data/v11_nla_ols_clean.csv
- data/v11_nz_archive_totals.csv
- data/v11_nz_casts_clean.csv
- data/v11_nz_duplicate_release_audit.csv
- data/v11_nz_fe_logit_clean.csv
- data/v11_nz_lakes_summary_clean.csv
- data/v11_nz_par_correlations.csv
- data/v11_nz_profiles_clean.csv
- data/v11_nz_release_accessions.csv
- data/v11_pde_22lakes_seasonal_diode.csv
- data/v11_pde_22lakes_seasonal_profiles.csv
- data/v11_s2_optics.csv
- data/v11_seasonal_feasibility_summary.csv
- data/v11_seasonal_heat_matching_trials.csv
- data/v11_seasonal_paired_sensitivity.csv
- data/v11_seasonal_summary.csv
- data/v11_sweden_cv_clean.csv
- data/v11_sweden_fe.csv
- data/v11_unseen16_calibration_grid.csv
- data/v11_unseen16_obs_support.csv
- data/v11_unseen16_selected_baselines.csv
- data/v11_us_kill_counts.csv
- data/v11_us_kills.csv
- data/v11_us_kills_date_bootstrap.csv
- data/v11_v5_benchmarks.csv
- figures/fig1_v11.pdf
- figures/fig1_v11.png
- figures/fig2_v11.pdf
- figures/fig2_v11.png
- figures/fig3_v11.pdf
- figures/fig3_v11.png
- figures/fig4_v11.pdf
- figures/fig4_v11.png
- figures/fig5_v11.pdf
- figures/fig5_v11.png
- scripts/plot_v11_fig1.R
- scripts/plot_v11_fig2.R
- scripts/plot_v11_fig3.R
- scripts/plot_v11_fig4.R
- scripts/plot_v11_fig5.R
- scripts/v11_clean_field_archives.py
- scripts/v11_plot_common.R
- scripts/v11_report.py
- scripts/v11_run_gamma_star_and_unseen16.py
- scripts/v11_run_seasonal_diode.py
- scripts/v11_simstrat.py
- tex/v11_values.tex
- V11_Execution_Summary.md

Updated files include both manuscript TeX sources, both manuscript PDFs in tex/ and at the project root, their TeX/BibTeX build products and logs, tex/references.bib and the synchronized shared values.
