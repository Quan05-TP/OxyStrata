source("scripts/v12_plot_common.R")
suppressPackageStartupMessages({
  library(jsonlite)
})

# Exact decimal half-up formatter matching Python Decimal ROUND_HALF_UP
r_hu <- function(x, nd = 2) {
  s <- sign(x)
  ax <- abs(x) * (10^nd)
  v <- floor(ax + 0.5 + 1e-12) / (10^nd)
  v <- ifelse(v == 0, 0, s * v)
  sprintf(paste0("%.", nd, "f"), v)
}

fmt_p_hu <- function(p) {
  if (p < 1e-3) {
    ex <- floor(log10(p))
    m <- r_hu(p / (10^ex), 1)
    return(sprintf("%s×10^%d", m, ex))
  }
  if (p < 0.01) return(r_hu(p, 4))
  r_hu(p, 3)
}

# Panel a: Multi-network field evidence (16 primary lakes, 3 networks)
p1 <- fromJSON("data/ng85_phase1_audit_report.json")
pb_p1 <- p1$pooled_temperate_boreal
aft_io <- p1$censored_onset_mle_temperate_boreal$anoxia_lt1mgl_jun1_random_intercept_all_lakes

make_row <- function(grp, label, est, lo, hi, n_lk, unit_lbl, p_lk, extra_p = NULL) {
  tcrit <- qt(0.975, df = n_lk - 1)
  se_cr1 <- max((hi - lo) / (2 * tcrit), 1e-9)
  t_val <- est / se_cr1
  t_lo <- lo / se_cr1
  t_hi <- hi / se_cr1
  p_txt <- sprintf("p_lk=%s", fmt_p_hu(p_lk))
  if (!is.null(extra_p)) p_txt <- paste0(p_txt, "; ", extra_p)
  data.frame(grp = grp, label = label, t = t_val, tlo = t_lo, thi = t_hi,
             ann = sprintf("%s (%s)", unit_lbl, p_txt), stringsAsFactors = FALSE)
}

p1_rows <- bind_rows(
  make_row("Winter–spring gate\n(+10 d earlier ice-off)", "Spring bottom DO (n=262)",
           pb_p1$earlier10d_vs_spring_do_bot$slope, pb_p1$earlier10d_vs_spring_do_bot$ci_lake_95[1], pb_p1$earlier10d_vs_spring_do_bot$ci_lake_95[2],
           pb_p1$earlier10d_vs_spring_do_bot$n_phys_lakes, "+0.517 mg/L", pb_p1$earlier10d_vs_spring_do_bot$p_lake_cr1),
  make_row("Winter–spring gate\n(+10 d earlier ice-off)", "Thermal Csat(T) (n=246)",
           pb_p1$earlier10d_vs_spring_do_csat$slope, pb_p1$earlier10d_vs_spring_do_csat$ci_lake_95[1], pb_p1$earlier10d_vs_spring_do_csat$ci_lake_95[2],
           pb_p1$earlier10d_vs_spring_do_csat$n_phys_lakes, "+0.0005 mg/L", pb_p1$earlier10d_vs_spring_do_csat$p_lake_cr1),
  make_row("Winter–spring gate\n(+10 d earlier ice-off)", "Late-summer Qh (n=247)",
           pb_p1$earlier10d_vs_ls_qh_mjm2$slope, pb_p1$earlier10d_vs_ls_qh_mjm2$ci_lake_95[1], pb_p1$earlier10d_vs_ls_qh_mjm2$ci_lake_95[2],
           pb_p1$earlier10d_vs_ls_qh_mjm2$n_phys_lakes, "+11.42 MJ/m²", pb_p1$earlier10d_vs_ls_qh_mjm2$p_lake_cr1),
  make_row("Winter–spring gate\n(+10 d earlier ice-off)", "Late-summer Tbot (n=247)",
           pb_p1$earlier10d_vs_ls_t_bot$slope, pb_p1$earlier10d_vs_ls_t_bot$ci_lake_95[1], pb_p1$earlier10d_vs_ls_t_bot$ci_lake_95[2],
           pb_p1$earlier10d_vs_ls_t_bot$n_phys_lakes, "+0.347 °C", pb_p1$earlier10d_vs_ls_t_bot$p_lake_cr1),
  make_row("Winter–spring gate\n(+10 d earlier ice-off)", "Anoxia onset AFT (n=264)",
           aft_io$slope_days_per_10d_earlier, aft_io$ci_lake_95[1], aft_io$ci_lake_95[2],
           aft_io$n_phys_lakes, "−3.35 d", aft_io$p_lake_cr1),
  make_row("Winter–spring gate\n(+10 d earlier ice-off)", "Oxythermal H17 (n=247)",
           pb_p1$earlier10d_vs_ls_h17_oxy_mean$slope, pb_p1$earlier10d_vs_ls_h17_oxy_mean$ci_lake_95[1], pb_p1$earlier10d_vs_ls_h17_oxy_mean$ci_lake_95[2],
           pb_p1$earlier10d_vs_ls_h17_oxy_mean$n_phys_lakes, "−0.432 m", pb_p1$earlier10d_vs_ls_h17_oxy_mean$p_lake_cr1),
  make_row("Summer 5-d heatwave\n(per HW day)", "Aug surface T (n=245)",
           pb_p1$hw5_prev14_vs_aug_t_surf$slope, pb_p1$hw5_prev14_vs_aug_t_surf$ci_lake_95[1], pb_p1$hw5_prev14_vs_aug_t_surf$ci_lake_95[2],
           pb_p1$hw5_prev14_vs_aug_t_surf$n_phys_lakes, "+0.361 °C/d", pb_p1$hw5_prev14_vs_aug_t_surf$p_lake_cr1),
  make_row("Summer 5-d heatwave\n(per HW day)", "Min bottom DO (n=263)",
           pb_p1$hw5_jun1_to_min_vs_ls_do_bot_min$slope, pb_p1$hw5_jun1_to_min_vs_ls_do_bot_min$ci_lake_95[1], pb_p1$hw5_jun1_to_min_vs_ls_do_bot_min$ci_lake_95[2],
           pb_p1$hw5_jun1_to_min_vs_ls_do_bot_min$n_phys_lakes, "+0.0144 mg/L/d", pb_p1$hw5_jun1_to_min_vs_ls_do_bot_min$p_lake_cr1,
           sprintf("p_perm=%s", fmt_p_hu(pb_p1$hw5_jun1_to_min_vs_ls_do_bot_min$p_perm)))
)
p1_rows$label <- factor(p1_rows$label, levels = rev(p1_rows$label))

pa <- ggplot(p1_rows, aes(x = t, y = label, colour = grp)) +
  geom_vline(xintercept = 0, colour = "#8C9AA1", linetype = "dashed", linewidth = 0.45) +
  annotate("rect", xmin = -2.14, xmax = 2.14, ymin = -Inf, ymax = Inf, fill = PAL_SAND, alpha = 0.45) +
  geom_errorbar(aes(xmin = tlo, xmax = thi), orientation = "y", width = 0.26, linewidth = 0.85) +
  geom_point(size = 2.8) +
  geom_text(aes(x = pmax(thi, 0) + 0.35, label = ann), hjust = 0, size = 2.35, fontface = "bold", colour = PAL_INK) +
  scale_colour_manual(values = c("Winter–spring gate\n(+10 d earlier ice-off)" = PAL_BLUE,
                                 "Summer 5-d heatwave\n(per HW day)" = PAL_RED), name = NULL) +
  scale_x_continuous(limits = c(-6.5, 22.5), breaks = seq(-4, 12, 4)) +
  labs(
    tag = "a",
    title = "Multi-network field evidence (16 lakes, 3 networks)",
    subtitle = "Exact lake-CR1 t-ratios (β / SE_lake; df = 12–15, shaded ±2.14 ref band)",
    x = "Lake-clustered t-ratio (β / SE_lake)", y = NULL
  ) +
  theme(legend.position = "bottom", axis.text.y = element_text(size = 7.7, face = "bold"), plot.margin = margin(6, 12, 6, 8))

# Panel b: Seasonal-Ice Lakes (audited exorheic freshwater cohort) 3-Model Deep Heat Injection
coh2 <- read.csv("data/ng90_cohort_280lakes_global.csv", stringsAsFactors = FALSE)
rc2 <- table(coh2$regime)
n_si <- rc2[["Temperate_Boreal_Seasonal_Ice"]] + rc2[["Arctic_Subarctic_Short_Isolation"]] + rc2[["High_Alpine_Long_Ice"]]
da <- read.csv("data/ng90_phase3_3model_paired_deltas_280lakes.csv", stringsAsFactors = FALSE) |>
  filter(fsed_mmol == -40, scenario %in% c("WINT_WARM_4C", "SUMMER_HW5_6C")) |>
  mutate(
    mod_f = factor(model, levels = c("GeoGate_Oxy", "Simstrat_AED2", "GLM_v305"),
                   labels = c("GeoGate-Oxy", "Simstrat+AED2", "GLM v3.05")),
    scen_f = factor(scenario, levels = c("WINT_WARM_4C", "SUMMER_HW5_6C"),
                    labels = c("Winter–spring +4 °C\n(8-yr paired)", "Summer 5-d HW +6 °C\n(isolated 2019)")),
    reg_short = factor(regime,
      levels = c("Temperate_Boreal_Seasonal_Ice", "Arctic_Subarctic_Short_Isolation", "High_Alpine_Long_Ice", "Marginal_Ice_Warm_Monomictic"),
      labels = c(sprintf("Temp/Bor\n(n=%d)", rc2[["Temperate_Boreal_Seasonal_Ice"]]),
                 sprintf("Arctic\n(n=%d)", rc2[["Arctic_Subarctic_Short_Isolation"]]),
                 sprintf("Alpine\n(n=%d)", rc2[["High_Alpine_Long_Ice"]]),
                 sprintf("Warm-Mono\n(n=%d)", rc2[["Marginal_Ice_Warm_Monomictic"]])))
  )

da_si <- da |> filter(regime != "Marginal_Ice_Warm_Monomictic")
med_w4 <- da_si |> filter(scenario == "WINT_WARM_4C") |> group_by(mod_f, reg_short) |> summarise(m = median(d_ls_qh_mjm2, na.rm = TRUE), .groups = "drop")
qh_min <- min(med_w4$m); qh_max <- max(med_w4$m)

pb <- ggplot(da_si, aes(x = mod_f, y = d_ls_qh_mjm2, fill = scen_f, colour = scen_f)) +
  geom_hline(yintercept = 0, colour = "#7D8C94", linetype = "dashed", linewidth = 0.4) +
  geom_violin(position = position_dodge(0.82), alpha = 0.35, linewidth = 0.45, trim = TRUE, scale = "width") +
  geom_jitter(position = position_jitterdodge(jitter.width = 0.12, dodge.width = 0.82), size = 0.65, alpha = 0.34) +
  geom_boxplot(position = position_dodge(0.82), width = 0.18, outlier.shape = NA, fill = "white", linewidth = 0.55) +
  facet_wrap(~reg_short, nrow = 1) +
  scale_fill_manual(values = c("Winter–spring +4 °C\n(8-yr paired)" = PAL_RED, "Summer 5-d HW +6 °C\n(isolated 2019)" = PAL_SKY), name = NULL) +
  scale_colour_manual(values = c("Winter–spring +4 °C\n(8-yr paired)" = PAL_RED, "Summer 5-d HW +6 °C\n(isolated 2019)" = PAL_BLUE), name = NULL) +
  coord_cartesian(ylim = c(-18, 66)) +
  labs(
    tag = "b",
    title = sprintf("Three-model deep heat injection (%d seasonal-ice lakes)", n_si),
    subtitle = sprintf("Sustained winter–spring +4 °C (8-yr) vs. isolated 2019 5-d +6 °C HW;\nall 3 solvers show positive regime medians (%+.1f to %+.1f MJ/m²)", qh_min, qh_max),
    x = NULL, y = expression(bold("Late-summer hypolimnetic "*Delta*Q[h]*" (MJ m"^-2*")"))
  ) +
  theme(legend.position = "bottom", axis.text.x = element_text(angle = 18, hjust = 1, size = 7.7), plot.margin = margin(6, 12, 6, 10))

# Panel c: Zero-floor-free initially oxygenated stratification diode (Fsed = -15 mmol/m2/d, 280 lakes!)
diode_raw <- read.csv("data/ng90_phase3_stratification_diode_280lakes.csv", stringsAsFactors = FALSE) |>
  filter(fsed_mmol == -15) |>
  mutate(
    oxy_ok = (ctrl_oxy_ge_05 == "True" | ctrl_oxy_ge_05 == TRUE),
    ex_015 = (exceeds_015_hw10 == "True" | exceeds_015_hw10 == TRUE),
    abs_ddo = abs(d_hw10_do_bot),
    status = ifelse(ex_015, "Exceeds ±0.15 mg/L", "Within ±0.15 mg/L")
  ) |>
  filter(oxy_ok)

g_sub <- diode_raw |> filter(model == "GeoGate_Oxy")
s_sub <- diode_raw |> filter(model == "Simstrat_AED2")
lbl_g <- sprintf("GeoGate-Oxy (oxy n=%d; %d > 0.15)", nrow(g_sub), sum(g_sub$ex_015))
lbl_s <- sprintf("Simstrat+AED2 (oxy n=%d; %d > 0.15)", nrow(s_sub), sum(s_sub$ex_015))
diode_raw$mod_f <- factor(diode_raw$model, levels = c("GeoGate_Oxy", "Simstrat_AED2"), labels = c(lbl_g, lbl_s))

s_ex_dt <- median(s_sub$ctrl_dt_strat_C[s_sub$ex_015], na.rm = TRUE)
s_sh_dt <- median(s_sub$ctrl_dt_strat_C[!s_sub$ex_015], na.rm = TRUE)

pc <- ggplot(diode_raw, aes(x = ctrl_dt_strat_C, y = abs_ddo, colour = status, fill = status)) +
  annotate("rect", xmin = -Inf, xmax = Inf, ymin = 0, ymax = 0.15, fill = PAL_SAND, alpha = 0.55) +
  geom_hline(yintercept = 0.15, colour = PAL_RED, linetype = "dashed", linewidth = 0.55) +
  geom_point(shape = 21, size = 1.85, stroke = 0.25, alpha = 0.80) +
  facet_wrap(~mod_f, nrow = 1) +
  scale_colour_manual(values = c("Within ±0.15 mg/L" = PAL_BLUE, "Exceeds ±0.15 mg/L" = PAL_RED), name = NULL) +
  scale_fill_manual(values = c("Within ±0.15 mg/L" = PAL_SKY, "Exceeds ±0.15 mg/L" = PAL_PEACH), name = NULL) +
  scale_y_continuous(trans = "pseudo_log", breaks = c(0, 0.15, 0.5, 1, 2, 4)) +
  labs(
    tag = "c",
    title = "Floor-free shielding under +6 °C HW (CTRL DO ≥ 0.5 mg/L)",
    subtitle = sprintf("Low-demand oxygenated subset (Fsed = −15): Simstrat |ΔDO|>0.15 exceptions cluster in weakly\nstratified basins (median ΔT = %.2f °C vs. %.2f °C in shielded basins)", s_ex_dt, s_sh_dt),
    x = expression(bold("Baseline late-summer surface-to-bottom "*Delta*"T (°C)")),
    y = expression(bold("|10-d "*Delta*"DO"[bot]*"| (mg L"^-1*")"))
  ) +
  theme(legend.position = "bottom", strip.text = element_text(size = 7.7), plot.margin = margin(6, 14, 6, 8))

# Panel d: Shared buoy-storm benchmark directly from raw CSV (219/219 for dh3 & T3; EXACT common n=186 for z_th3!)
st_raw <- read.csv("data/ng85_phase2a_3model_storms.csv", stringsAsFactors = FALSE)
p2a_w <- fromJSON("data/ng85_phase2a_wind_storm_summary.json")$paired_comparisons$sub48_SymMix_minus_Const_dh3
zcols <- c("SymMix_eta_sub48_err_zth3", "Const_eta0_sub48_err_zth3", "GLM_err_zth3", "Simstrat_kEps_err_zth3")
st_com <- st_raw[complete.cases(st_raw[, zcols]), ]

st_df <- tibble(
  mod_f = factor(
    rep(c("GeoGate-η\n(30-min)", "Const-η0\n(ablation)", "GLM v3.05\n(Lagrangian)", "Simstrat\n(k–ε)"), times = 3),
    levels = c("GeoGate-η\n(30-min)", "Const-η0\n(ablation)", "GLM v3.05\n(Lagrangian)", "Simstrat\n(k–ε)")
  ),
  metric = factor(
    rep(c("3-d Δh_ML MAE (m)\n(n = 219)", "3-d Profile T RMSE (°C)\n(n = 219)", "3-d z_th MAE (m)\n(common n = 186)"), each = 4),
    levels = c("3-d Δh_ML MAE (m)\n(n = 219)", "3-d Profile T RMSE (°C)\n(n = 219)", "3-d z_th MAE (m)\n(common n = 186)")
  ),
  val = c(
    mean(st_raw$SymMix_eta_sub48_err_dh3), mean(st_raw$Const_eta0_sub48_err_dh3), mean(st_raw$GLM_err_dh3), mean(st_raw$Simstrat_kEps_err_dh3),
    mean(st_raw$SymMix_eta_sub48_rmse_T3), mean(st_raw$Const_eta0_sub48_rmse_T3), mean(st_raw$GLM_rmse_T3), mean(st_raw$Simstrat_kEps_rmse_T3),
    mean(st_com$SymMix_eta_sub48_err_zth3), mean(st_com$Const_eta0_sub48_err_zth3), mean(st_com$GLM_err_zth3), mean(st_com$Simstrat_kEps_err_zth3)
  )
) |>
  mutate(lbl = sapply(val, r_hu, nd = 2))

pd <- ggplot(st_df, aes(x = metric, y = val, fill = mod_f)) +
  geom_col(position = position_dodge(0.78), width = 0.68, colour = PAL_INK, linewidth = 0.3) +
  geom_text(aes(label = lbl), position = position_dodge(0.78), vjust = -0.35, size = 2.45, fontface = "bold", colour = PAL_INK) +
  scale_fill_manual(values = c("GeoGate-η\n(30-min)" = PAL_BLUE, "Const-η0\n(ablation)" = PAL_SAND,
                               "GLM v3.05\n(Lagrangian)" = PAL_GOLD, "Simstrat\n(k–ε)" = PAL_PEACH), name = NULL) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.16))) +
  labs(
    tag = "d",
    title = "Shared-storm mixing benchmark (219 buoy storms)",
    subtitle = sprintf("GeoGate-η cuts Δh_ML MAE by %+.2f m vs. Const-η0 (CI [%.2f, %.2f])\nand leads Δh_ML & T RMSE; GLM leads common-support z_th (%.2f vs. %.2f m)",
                       p2a_w$mean_diff, p2a_w$lake_boot_ci95[1], p2a_w$lake_boot_ci95[2],
                       mean(st_com$GLM_err_zth3), mean(st_com$SymMix_eta_sub48_err_zth3)),
    x = NULL, y = "Error (m or °C)"
  ) +
  theme(legend.position = "bottom", legend.text = element_text(size = 7.7), plot.margin = margin(6, 12, 6, 10))

fig2 <- ((pa | pb) + plot_layout(widths = c(1.12, 1.24))) / ((pc | pd) + plot_layout(widths = c(1.14, 1.06))) +
  plot_layout(heights = c(1.05, 0.98))
save_ng_fig(fig2, 2, width = 13.0, height = 9.7)
