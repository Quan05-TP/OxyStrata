source("scripts/v12_plot_common.R")
suppressPackageStartupMessages({
  library(jsonlite)
})

# Panel a: Historical grouped-CV visit-matched O2 skill after Hondzo-Stefan K_hyp(A0) physical repair!
p2b_all <- fromJSON("data/ng85_phase2b_requal_report.json")
p2b <- p2b_all$grouped_cv_visit_matched_vs_baselines
th_geo <- p2b_all$zero_cal_thermal_ice_skill_common_WS10M$SymMix_Oxy$ls_t_bot_visit_C

cv_df <- data.frame(
  task = c(
    "LOLO anch inv\n(GeoGate vs AHOD)",
    "LNO anch inv\n(GeoGate vs AHOD)",
    "LNO anch inv\n(Simstrat vs AHOD)",
    "LOLO anch inv\n(Simstrat vs AHOD)",
    "LOYO free inv\n(GeoGate-kd vs AHOD)",
    "LOLO free inv\n(GeoGate-kd vs AHOD)",
    "LNO free inv\n(GeoGate-kd vs AHOD)",
    "LOYO free inv\n(Simstrat vs KnownMed)"
  ),
  group = c("Skillful transfer", "Skillful transfer", "Skillful transfer", "Skillful transfer",
            "Skillful transfer", "Skillful transfer", "Modest / null transfer", "Honest negative control"),
  red = 100 * c(
    p2b$SymMix_g0_LOLO_anch_inv_vs_AHOD$rel_reduction,
    p2b$SymMix_g0_LNO_anch_inv_vs_AHOD$rel_reduction,
    p2b$Simstrat_LNO_anch_inv_vs_AHOD$rel_reduction,
    p2b$Simstrat_LOLO_anch_inv_vs_AHOD$rel_reduction,
    p2b$SymMix_kd_LOYO_free_inv_vs_AHOD$rel_reduction,
    p2b$SymMix_kd_LOLO_free_inv_vs_AHOD$rel_reduction,
    p2b$SymMix_kd_LNO_free_inv_vs_AHOD$rel_reduction,
    p2b$Simstrat_LOYO_free_inv_vs_KnownLakeMed$rel_reduction
  ),
  lo = 100 * c(
    p2b$SymMix_g0_LOLO_anch_inv_vs_AHOD$ci95_lake_boot[1],
    p2b$SymMix_g0_LNO_anch_inv_vs_AHOD$ci95_lake_boot[1],
    p2b$Simstrat_LNO_anch_inv_vs_AHOD$ci95_lake_boot[1],
    p2b$Simstrat_LOLO_anch_inv_vs_AHOD$ci95_lake_boot[1],
    p2b$SymMix_kd_LOYO_free_inv_vs_AHOD$ci95_lake_boot[1],
    p2b$SymMix_kd_LOLO_free_inv_vs_AHOD$ci95_lake_boot[1],
    p2b$SymMix_kd_LNO_free_inv_vs_AHOD$ci95_lake_boot[1],
    p2b$Simstrat_LOYO_free_inv_vs_KnownLakeMed$ci95_lake_boot[1]
  ),
  hi = 100 * c(
    p2b$SymMix_g0_LOLO_anch_inv_vs_AHOD$ci95_lake_boot[2],
    p2b$SymMix_g0_LNO_anch_inv_vs_AHOD$ci95_lake_boot[2],
    p2b$Simstrat_LNO_anch_inv_vs_AHOD$ci95_lake_boot[2],
    p2b$Simstrat_LOLO_anch_inv_vs_AHOD$ci95_lake_boot[2],
    p2b$SymMix_kd_LOYO_free_inv_vs_AHOD$ci95_lake_boot[2],
    p2b$SymMix_kd_LOLO_free_inv_vs_AHOD$ci95_lake_boot[2],
    p2b$SymMix_kd_LNO_free_inv_vs_AHOD$ci95_lake_boot[2],
    p2b$Simstrat_LOYO_free_inv_vs_KnownLakeMed$ci95_lake_boot[2]
  ),
  stringsAsFactors = FALSE
)
cv_df$task <- factor(cv_df$task, levels = rev(cv_df$task))
cv_df$red_plot <- pmax(cv_df$red, -110)
cv_df$lo_plot  <- pmax(cv_df$lo, -115)
cv_df$hi_plot  <- pmin(pmax(cv_df$hi, -115), 95)
cv_df$lbl      <- ifelse(cv_df$red < -150, sprintf("← %.1f%% (off-scale)", cv_df$red), sprintf("%+.1f%%", cv_df$red))
cv_df$lbl_x    <- ifelse(cv_df$red < -150, -104, cv_df$hi_plot + 4)

pa <- ggplot(cv_df, aes(x = red_plot, y = task, colour = group)) +
  geom_vline(xintercept = 0, colour = PAL_INK, linetype = "dashed", linewidth = 0.5) +
  geom_errorbar(aes(xmin = lo_plot, xmax = hi_plot), orientation = "y", width = 0.25, linewidth = 0.85) +
  geom_point(size = 2.8) +
  geom_text(aes(x = lbl_x, label = lbl), hjust = 0, size = 2.45, fontface = "bold", colour = PAL_INK) +
  scale_colour_manual(values = c("Skillful transfer" = PAL_BLUE, "Modest / null transfer" = PAL_GOLD, "Honest negative control" = PAL_RED), name = NULL) +
  scale_x_continuous(limits = c(-120, 128), breaks = seq(-100, 100, 50)) +
  labs(
    tag = "a",
    title = "Historical grouped-CV O2 inventory skill (262 ly)",
    subtitle = sprintf("Shared-closure GeoGate-Oxy Tbot bias %+.2f °C (RMSE %.2f °C, r = %.2f);\nMAE reduction (%%) vs. baselines with lake-clustered 95%% CIs",
                       th_geo$bias, th_geo$rmse, th_geo$r_total),
    x = "MAE reduction vs. baseline (%)", y = NULL
  ) +
  theme(legend.position = "bottom", axis.text.y = element_text(size = 7.3, face = "bold"), legend.text = element_text(size = 7.4), plot.margin = margin(6, 14, 6, 8))

# Panel b: 280-Lake Pairwise Inter-Model Convergence with exact denominators
syn <- fromJSON("data/ng90_phase3_3model_synthesis_280lakes.json")
ima <- syn$inter_model_agreement$GeoGate_Oxy_vs_Simstrat_AED2$WINT_WARM_4C
io_gs <- ima$d_iceoff_doy
io_gg <- syn$inter_model_agreement$GeoGate_Oxy_vs_GLM_v305$WINT_WARM_4C$d_iceoff_doy
io_sg <- syn$inter_model_agreement$Simstrat_AED2_vs_GLM_v305$WINT_WARM_4C$d_iceoff_doy

da <- read.csv("data/ng90_phase3_3model_paired_deltas_280lakes.csv", stringsAsFactors = FALSE) |>
  filter(scenario == "WINT_WARM_4C", fsed_mmol == -40, model %in% c("GeoGate_Oxy", "Simstrat_AED2"))

m_sp_lbl <- sprintf("Stage-1 spring O2 gain (g m⁻²)\nρ = %.2f, %d/%d (%.1f%%) sign",
                    ima$d_spring_o2_inv_gm2$spearman_rho, ima$d_spring_o2_inv_gm2$n_sign_agree, ima$d_spring_o2_inv_gm2$n_sign_elig, 100 * ima$d_spring_o2_inv_gm2$n_sign_agree / ima$d_spring_o2_inv_gm2$n_sign_elig)
m_qh_lbl <- sprintf("Late-summer deep heat ΔQh (MJ m⁻²)\nρ = %.2f, %d/%d (%.1f%%) sign",
                    ima$d_ls_qh_mjm2$spearman_rho, ima$d_ls_qh_mjm2$n_sign_agree, ima$d_ls_qh_mjm2$n_sign_elig, 100 * ima$d_ls_qh_mjm2$n_sign_agree / ima$d_ls_qh_mjm2$n_sign_elig)

w_sp <- da |> select(lake_id, regime, model, d_spring_o2_inv_gm2) |>
  pivot_wider(names_from = model, values_from = d_spring_o2_inv_gm2) |>
  mutate(metric = m_sp_lbl) |>
  rename(x = GeoGate_Oxy, y = Simstrat_AED2)

w_qh <- da |> select(lake_id, regime, model, d_ls_qh_mjm2) |>
  pivot_wider(names_from = model, values_from = d_ls_qh_mjm2) |>
  mutate(metric = m_qh_lbl) |>
  rename(x = GeoGate_Oxy, y = Simstrat_AED2)

conv_df <- bind_rows(w_sp, w_qh) |>
  mutate(
    reg_f = factor(regime,
      levels = c("Temperate_Boreal_Seasonal_Ice", "Arctic_Subarctic_Short_Isolation", "High_Alpine_Long_Ice", "Marginal_Ice_Warm_Monomictic"),
      labels = c("Temp/Bor", "Arctic", "Alpine", "Marg./Warm"))
  ) |>
  filter(is.finite(x), is.finite(y))

pb <- ggplot(conv_df, aes(x = x, y = y, fill = reg_f)) +
  geom_hline(yintercept = 0, colour = "#A6B2B8", linewidth = 0.35) +
  geom_vline(xintercept = 0, colour = "#A6B2B8", linewidth = 0.35) +
  geom_abline(slope = 1, intercept = 0, colour = PAL_INK, linetype = "dashed", linewidth = 0.5) +
  geom_point(shape = 21, size = 1.85, colour = "white", stroke = 0.22, alpha = 0.84) +
  facet_wrap(~metric, scales = "free", nrow = 1) +
  scale_fill_manual(values = c("Temp/Bor" = PAL_BLUE, "Arctic" = PAL_SKY, "Alpine" = PAL_GOLD, "Marg./Warm" = PAL_RED), name = NULL) +
  scale_x_continuous(trans = "pseudo_log", breaks = c(-100, -10, 0, 10, 100)) +
  scale_y_continuous(trans = "pseudo_log", breaks = c(-100, -10, 0, 10, 100)) +
  labs(
    tag = "b",
    title = sprintf("%d-lake independent PDE convergence (+4 °C winter)", syn$n_cohort_lakes),
    subtitle = sprintf("GeoGate-Oxy (10-yr O2 resid 1.1×10⁻⁸ g m⁻²) vs. Simstrat+AED2;\nice-off sign agreement: %d/%d, %d/%d & %d/%d eligible pairs",
                       io_gs$n_sign_agree, io_gs$n_sign_elig, io_gg$n_sign_agree, io_gg$n_sign_elig, io_sg$n_sign_agree, io_sg$n_sign_elig),
    x = "GeoGate-Oxy (32-layer FV)", y = "Simstrat+AED2 (k–ε)"
  ) +
  theme(legend.position = "bottom", strip.text = element_text(size = 7.6), panel.spacing = unit(10, "pt"), plot.margin = margin(6, 12, 6, 10))

# Panel c: Independent Physical-Profile & Fishkill Corroboration (L1 Profiles & US 5-State Summerkills vs WI Pathogen Control)
l1 <- read.csv("data/v11_l1_strata.csv", stringsAsFactors = FALSE) |>
  filter(feature %in% c("water_hw_surf", "hw5", "early_spring_d")) |>
  mutate(
    lbl = case_when(
      outcome == "Obs_H20_Collapse" & feature == "water_hw_surf" ~ "L1 H20 collapse: Surface water HW",
      outcome == "Obs_H17_Collapse" & feature == "water_hw_surf" ~ "L1 H17 collapse: Surface water HW",
      outcome == "Obs_H20_Collapse" & feature == "early_spring_d" ~ "L1 H20 collapse: Early spring advance",
      outcome == "Obs_Bottom_Anoxia_1mg" & feature == "water_hw_surf" ~ "L1 Bottom anoxia: Surface water HW (null)",
      outcome == "Obs_Bottom_Anoxia_1mg" & feature == "hw5" ~ "L1 Bottom anoxia: 5-d air HW (null)",
      TRUE ~ NA_character_
    )
  ) |>
  filter(!is.na(lbl)) |>
  transmute(lbl, est = or_val, lo = or_lo, hi = or_hi, p = p,
            col_g = ifelse(grepl("null", lbl), "Null / Negative control", ifelse(grepl("Early spring", lbl), "Slow-burn spring gate", "Surface HW top-squeeze")))

us <- read.csv("data/v11_us_kills.csv", stringsAsFactors = FALSE) |>
  filter(subset %in% c("PeakStrat_5States_Hygienic_JulSep", "UpperMidwest_MN_WI_Hygienic_JulSep", "WI_Pathogen_Infectious_NegativeControl")) |>
  mutate(
    lbl = case_when(
      subset == "UpperMidwest_MN_WI_Hygienic_JulSep" & grepl("Early Spring", feature) ~ "US MN+WI summerkills (n=98): Early spring",
      subset == "PeakStrat_5States_Hygienic_JulSep" & grepl("Early Spring", feature) ~ "US 5-state Jul–Sep kills (n=201): Early spring",
      subset == "PeakStrat_5States_Hygienic_JulSep" & grepl("Hobday", feature) ~ "US 5-state Jul–Sep kills: 5-d HW (null)",
      subset == "WI_Pathogen_Infectious_NegativeControl" & grepl("Early Spring", feature) ~ "WI pathogen control (n=172): Early spring (neg)",
      TRUE ~ NA_character_
    )
  ) |>
  filter(!is.na(lbl)) |>
  transmute(lbl, est = or_val, lo = or_lo, hi = or_hi, p = p,
            col_g = ifelse(grepl("null|neg", lbl), "Null / Negative control", "Slow-burn spring gate"))

eco_or <- bind_rows(l1, us) |>
  mutate(
    lbl = factor(lbl, levels = rev(lbl)),
    p_txt = ifelse(p < 1e-3, sprintf("OR=%.2f (p=%.1e)", est, p), sprintf("OR=%.2f (p=%.3f)", est, p))
  )

pc <- ggplot(eco_or, aes(x = est, y = lbl, colour = col_g)) +
  geom_vline(xintercept = 1, colour = PAL_INK, linetype = "dashed", linewidth = 0.5) +
  geom_errorbar(aes(xmin = lo, xmax = hi), orientation = "y", width = 0.25, linewidth = 0.85) +
  geom_point(size = 2.7) +
  geom_text(aes(x = hi + 0.05, label = p_txt), hjust = 0, size = 2.45, fontface = "bold", colour = PAL_INK) +
  scale_colour_manual(values = c("Slow-burn spring gate" = PAL_BLUE, "Surface HW top-squeeze" = PAL_GOLD, "Null / Negative control" = PAL_RED), name = NULL) +
  scale_x_continuous(limits = c(0.65, 2.82), breaks = c(0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25)) +
  labs(
    tag = "c",
    title = "Physical profiles (L1) & US 5-state fishkill associations",
    subtitle = "Surface HWs compress upper habitat (H20 OR=1.55) with null bottom anoxia;\nearly spring associates with natural summerkills (OR=1.50–1.80), not pathogen kills",
    x = "Odds ratio per +1 SD (95% CI)", y = NULL
  ) +
  theme(legend.position = "bottom", axis.text.y = element_text(size = 7.4, face = "bold"), legend.text = element_text(size = 7.6), plot.margin = margin(6, 14, 6, 8))

# Panel d: Repaired 139-Lake Cross-Regime Probe (Warm-Arctic Contrast + Swiss-Removal Transparency!) & Sweden CPUE
pr <- fromJSON("data/ng90_repaired_probe_audit_summary.json")$models
pr_df <- data.frame(
  spec = c(
    "Full record\n(139 lk, 2,724 ly)",
    "Strict ≥85% depth\n(128 lk, 2,578 ly)",
    "Common 2000–25\n(121 lk, 1,702 ly)",
    "Lake-detrended\n(exact DoF)",
    "Swiss removed\n(leave-net-out)"
  ),
  diff = c(
    pr$full_rel_depth$Warm_minus_Arctic$diff,
    pr$strict_85pct_synced$Warm_minus_Arctic$diff,
    pr$common_2000_2025_rel_depth$Warm_minus_Arctic$diff,
    pr$lake_specific_detrend_exact_dof$Warm_minus_Arctic$diff,
    pr$swiss_removed_full_rel_depth$Warm_minus_Arctic$diff
  ),
  lo = c(
    pr$full_rel_depth$Warm_minus_Arctic$ci95[1],
    pr$strict_85pct_synced$Warm_minus_Arctic$ci95[1],
    pr$common_2000_2025_rel_depth$Warm_minus_Arctic$ci95[1],
    pr$lake_specific_detrend_exact_dof$Warm_minus_Arctic$ci95[1],
    pr$swiss_removed_full_rel_depth$Warm_minus_Arctic$ci95[1]
  ),
  hi = c(
    pr$full_rel_depth$Warm_minus_Arctic$ci95[2],
    pr$strict_85pct_synced$Warm_minus_Arctic$ci95[2],
    pr$common_2000_2025_rel_depth$Warm_minus_Arctic$ci95[2],
    pr$lake_specific_detrend_exact_dof$Warm_minus_Arctic$ci95[2],
    pr$swiss_removed_full_rel_depth$Warm_minus_Arctic$ci95[2]
  ),
  p = c(
    pr$full_rel_depth$Warm_minus_Arctic$p_series,
    pr$strict_85pct_synced$Warm_minus_Arctic$p_series,
    pr$common_2000_2025_rel_depth$Warm_minus_Arctic$p_series,
    pr$lake_specific_detrend_exact_dof$Warm_minus_Arctic$p_series,
    pr$swiss_removed_full_rel_depth$Warm_minus_Arctic$p_series
  ),
  grp = c("Pooled probe (native MERRA-2)", "Pooled probe (native MERRA-2)", "Pooled probe (native MERRA-2)",
          "Pooled probe (native MERRA-2)", "Swiss-removed sensitivity"),
  stringsAsFactors = FALSE
) |>
  mutate(
    spec = factor(spec, levels = rev(spec)),
    lo_c = pmax(lo, -1.05),
    hi_c = pmin(hi, 1.05),
    lbl = ifelse(grp == "Swiss-removed sensitivity",
                 sprintf("%+.2f (p=%.2f; CI [%.2f, %+.2f])", diff, p, lo, hi),
                 sprintf("%+.3f (p=%.4f)", diff, p))
  )

pd <- ggplot(pr_df, aes(x = diff, y = spec, colour = grp)) +
  geom_vline(xintercept = 0, colour = PAL_INK, linetype = "dashed", linewidth = 0.5) +
  geom_errorbar(aes(xmin = lo_c, xmax = hi_c), orientation = "y", width = 0.22, linewidth = 0.85) +
  geom_point(size = 2.8) +
  geom_text(data = pr_df |> filter(grp != "Swiss-removed sensitivity"),
            aes(x = 0.05, label = lbl), hjust = 0, size = 2.40, fontface = "bold", colour = PAL_INK) +
  geom_text(data = pr_df |> filter(grp == "Swiss-removed sensitivity"),
            aes(x = 0.0, label = lbl), hjust = 0.5, vjust = -1.15, size = 2.35, fontface = "bold", colour = PAL_RED) +
  scale_colour_manual(values = c("Pooled probe (native MERRA-2)" = PAL_BLUE, "Swiss-removed sensitivity" = PAL_RED), name = NULL) +
  scale_x_continuous(limits = c(-1.12, 1.12), breaks = c(-1.0, -0.5, 0.0, 0.5, 1.0)) +
  labs(
    tag = "d",
    title = "Repaired 139-lake probe: Warm minus Arctic DO slope",
    subtitle = "Native MERRA-2 & strict pre-cast exposure (81 series; wild boot p = 0.022);\nSwiss-removed leave-network-out shown transparently in red (underpowered)",
    x = expression(bold("Warm minus Arctic late-summer DO contrast (mg L"^-1*" °C"^-1*")")), y = NULL
  ) +
  theme(legend.position = "bottom", axis.text.y = element_text(size = 7.4, face = "bold"), legend.text = element_text(size = 7.5), plot.margin = margin(6, 12, 6, 8))

fig4 <- ((pa | pb) + plot_layout(widths = c(1.02, 1.15))) / ((pc | pd) + plot_layout(widths = c(1.18, 1.02))) +
  plot_layout(heights = c(1.0, 1.0))
save_ng_fig(fig4, 4, width = 12.8, height = 9.6)
