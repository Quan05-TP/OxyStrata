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

# Panel a: Multi-network field evidence with EXACT lake-CR1 t-ratios using qt(0.975, df = n_lakes - 1)!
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

# Panel b: 120 Seasonal-Ice Lakes 3-Model Deep Heat Injection
da <- read.csv("data/ng85_phase3_3model_paired_deltas.csv", stringsAsFactors = FALSE) |>
  filter(fsed_mmol == -40, scenario %in% c("WINT_WARM_4C", "SUMMER_HW5_6C")) |>
  mutate(
    mod_f = factor(model, levels = c("SymMix_Oxy", "Simstrat_AED2", "GLM_v305"),
                   labels = c("SymMix-Oxy", "Simstrat+AED2", "GLM v3.05")),
    scen_f = factor(scenario, levels = c("WINT_WARM_4C", "SUMMER_HW5_6C"),
                    labels = c("Winter–spring +4 °C\n(8-yr paired)", "Summer 5-d HW +6 °C\n(isolated 2019)")),
    reg_short = factor(regime,
      levels = c("Temperate_Boreal_Seasonal_Ice", "Arctic_Subarctic_Short_Isolation", "High_Alpine_Long_Ice", "Marginal_Ice_Warm_Monomictic"),
      labels = c("Temp/Bor\n(n=70)", "Arctic\n(n=30)", "Alpine\n(n=20)", "Warm-Mono\n(n=30)"))
  )

pb <- ggplot(da |> filter(regime != "Marginal_Ice_Warm_Monomictic"),
             aes(x = mod_f, y = d_ls_qh_mjm2, fill = scen_f, colour = scen_f)) +
  geom_hline(yintercept = 0, colour = "#7D8C94", linetype = "dashed", linewidth = 0.4) +
  geom_violin(position = position_dodge(0.82), alpha = 0.35, linewidth = 0.45, trim = TRUE, scale = "width") +
  geom_jitter(position = position_jitterdodge(jitter.width = 0.12, dodge.width = 0.82), size = 0.75, alpha = 0.38) +
  geom_boxplot(position = position_dodge(0.82), width = 0.18, outlier.shape = NA, fill = "white", linewidth = 0.55) +
  facet_wrap(~reg_short, nrow = 1) +
  scale_fill_manual(values = c("Winter–spring +4 °C\n(8-yr paired)" = PAL_RED, "Summer 5-d HW +6 °C\n(isolated 2019)" = PAL_SKY), name = NULL) +
  scale_colour_manual(values = c("Winter–spring +4 °C\n(8-yr paired)" = PAL_RED, "Summer 5-d HW +6 °C\n(isolated 2019)" = PAL_BLUE), name = NULL) +
  coord_cartesian(ylim = c(-18, 66)) +
  labs(
    tag = "b",
    title = "Three-model deep heat injection (120 seasonal-ice lakes)",
    subtitle = "Sustained winter–spring +4 °C (8-yr) vs. isolated 2019 5-d +6 °C HW;\nall 3 solvers converge on positive deep heat (+2.3 to +28.0 MJ/m²)",
    x = NULL, y = expression(bold("Late-summer hypolimnetic "*Delta*Q[h]*" (MJ m"^-2*")"))
  ) +
  theme(legend.position = "bottom", axis.text.x = element_text(angle = 18, hjust = 1, size = 7.7), plot.margin = margin(6, 12, 6, 10))

# Panel c: Stratification diode scatter (threshold-only legend; NO categorical polymictic label!)
diode <- read.csv("data/ng85_phase3_stratification_diode.csv", stringsAsFactors = FALSE) |>
  mutate(
    mod_f = factor(model, levels = c("SymMix_Oxy", "Simstrat_AED2"), labels = c("SymMix-Oxy (5/150 > 0.15)", "Simstrat+AED2 (30/150 > 0.15)")),
    abs_ddo = abs(d_hw10_do_bot),
    status = ifelse(exceeds_015_hw10 == "True" | exceeds_015_hw10 == TRUE, "Exceeds ±0.15 mg/L", "Within ±0.15 mg/L")
  )

pc <- ggplot(diode, aes(x = ctrl_dt_strat_C, y = abs_ddo, colour = status, fill = status)) +
  annotate("rect", xmin = -Inf, xmax = Inf, ymin = 0, ymax = 0.15, fill = PAL_SAND, alpha = 0.55) +
  geom_hline(yintercept = 0.15, colour = PAL_RED, linetype = "dashed", linewidth = 0.55) +
  geom_point(shape = 21, size = 1.9, stroke = 0.28, alpha = 0.80) +
  facet_wrap(~mod_f, nrow = 1) +
  scale_colour_manual(values = c("Within ±0.15 mg/L" = PAL_BLUE, "Exceeds ±0.15 mg/L" = PAL_RED), name = NULL) +
  scale_fill_manual(values = c("Within ±0.15 mg/L" = PAL_SKY, "Exceeds ±0.15 mg/L" = PAL_PEACH), name = NULL) +
  scale_y_continuous(trans = "pseudo_log", breaks = c(0, 0.15, 0.5, 1, 2, 4)) +
  labs(
    tag = "c",
    title = "Stratification shields deep O2 under +6 °C HW (150 lakes)",
    subtitle = "Simstrat |ΔDO|>0.15 exceptions (n=30) cluster in weakly stratified basins\n(median CTRL ΔT = 0.31 °C vs. 14.43 °C in remaining n=120 basins)",
    x = expression(bold("Baseline late-summer surface-to-bottom "*Delta*"T (°C)")),
    y = expression(bold("|10-d "*Delta*"DO"[bot]*"| (mg L"^-1*")"))
  ) +
  theme(legend.position = "bottom", strip.text = element_text(size = 8.0), plot.margin = margin(6, 14, 6, 8))

# Panel d: Shared buoy-storm benchmark directly from raw CSV (219/219 for dh3 & T3; EXACT common n=186 for z_th3!)
st_raw <- read.csv("data/ng85_phase2a_3model_storms.csv", stringsAsFactors = FALSE)
zcols <- c("SymMix_eta_sub48_err_zth3", "Const_eta0_sub48_err_zth3", "GLM_err_zth3", "Simstrat_kEps_err_zth3")
st_com <- st_raw[complete.cases(st_raw[, zcols]), ]

st_df <- tibble(
  mod_f = factor(
    rep(c("SymMix-η\n(30-min)", "Const-η0\n(ablation)", "GLM v3.05\n(Lagrangian)", "Simstrat\n(k–ε)"), times = 3),
    levels = c("SymMix-η\n(30-min)", "Const-η0\n(ablation)", "GLM v3.05\n(Lagrangian)", "Simstrat\n(k–ε)")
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
  scale_fill_manual(values = c("SymMix-η\n(30-min)" = PAL_BLUE, "Const-η0\n(ablation)" = PAL_SAND,
                               "GLM v3.05\n(Lagrangian)" = PAL_GOLD, "Simstrat\n(k–ε)" = PAL_PEACH), name = NULL) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.16))) +
  labs(
    tag = "d",
    title = "Shared-storm mixing benchmark (219 buoy storms)",
    subtitle = "SymMix-η cuts Δh_ML MAE by −0.62 m vs. Const-η0 (CI [−1.11, −0.17])\nand leads Δh_ML & T RMSE; GLM leads common-support z_th (1.02 vs. 1.06 m)",
    x = NULL, y = "Error (m or °C)"
  ) +
  theme(legend.position = "bottom", legend.text = element_text(size = 7.7), plot.margin = margin(6, 12, 6, 10))

fig2 <- ((pa | pb) + plot_layout(widths = c(1.12, 1.24))) / ((pc | pd) + plot_layout(widths = c(1.14, 1.06))) +
  plot_layout(heights = c(1.05, 0.98))
save_ng_fig(fig2, 2, width = 13.0, height = 9.7)
