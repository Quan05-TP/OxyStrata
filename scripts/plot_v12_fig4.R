source("scripts/v12_plot_common.R")

# Panel a: Dense 1-m depth-resolved NZ volcanic paired lake profiles (Rotoiti vs Rotoma, 15.00 km geodesic apart)
prof <- v11("nz_profiles_clean") |>
  mutate(
    season = factor(season, levels = c("Winter", "Late summer")),
    lake   = factor(lake, levels = c("Lake Rotoiti", "Lake Rotoma"),
                    labels = c("Rotoiti (Kd = 0.42 m⁻¹, 94% anox.)", "Rotoma (Kd = 0.14 m⁻¹, 0% anox.)"))
  )

pa <- ggplot(prof, aes(do_med, z_bin, colour = season, fill = season)) +
  geom_vline(xintercept = 1, linetype = "dashed", colour = PAL_RED, linewidth = 0.42) +
  geom_vline(xintercept = 3, linetype = "dotted", colour = PAL_MUTED, linewidth = 0.42) +
  geom_ribbon(aes(xmin = do_q25, xmax = do_q75), alpha = 0.28, colour = NA, orientation = "y") +
  geom_path(linewidth = 0.95) +
  facet_wrap(~lake, ncol = 2) +
  scale_y_reverse(breaks = seq(0, 100, 25)) +
  scale_x_continuous(breaks = c(0, 2.5, 5.0, 7.5, 10.0), expand = c(0.04, 0.04)) +
  scale_colour_manual(values = c("Winter" = PAL_RED, "Late summer" = PAL_BLUE), name = NULL) +
  scale_fill_manual(values = c("Winter" = PAL_PEACH, "Late summer" = PAL_SKY), name = NULL) +
  labs(
    tag = "a",
    title = "Paired New Zealand volcanic lakes (1-m depth profiles)",
    subtitle = "81 qualifying casts (Rotoiti 33/19, Rotoma 13/16)  |  8-lake thermal atten. = 96.0%\nMedian coordinates 15.00 km apart (ArcPy WGS84 geodesic)",
    x = "Dissolved oxygen (mg/L)", y = "Cast depth (m)"
  ) + theme(panel.spacing.x = unit(18, "pt"), strip.text = element_text(size = 7.4))

# Panel b: Lake Biwa KU1 10-yr winter air vs deep DO + NZ 9-lake PAR-DO multi-variable bubble scatter
biwa <- v11("biwa_annual")
pb_left <- ggplot(biwa, aes(jfm, ob)) +
  geom_smooth(method = "lm", se = TRUE, colour = PAL_BLUE, fill = PAL_SKY, alpha = 0.30, linewidth = 0.8) +
  geom_point(aes(fill = ob), shape = 21, colour = "white", stroke = 0.55, size = 3.6) +
  geom_text_repel(aes(label = year), size = 2.4, colour = PAL_INK, fontface = "bold", box.padding = 0.25, seed = 4) +
  scale_fill_gradientn(colours = c(PAL_RED, PAL_GOLD, PAL_SKY, PAL_BLUE), guide = "none") +
  labs(
    title = "Lake Biwa KU1 (Japan)",
    subtitle = "Deep-T reg. (58 casts, 10 yr): P = 1.31×10⁻⁴\nPlotted Jul–Nov min DO (8 yr): ρ = −0.810 (P = 0.022)",
    x = "Jan–Mar mean air T (°C)", y = "Jul–Nov min deep DO (mg/L)"
  ) + theme(plot.title = element_text(size = 9.2), plot.subtitle = element_text(size = 7.0), plot.margin = margin(6, 12, 6, 6))

nz9 <- v11("nz_lakes_summary_clean") |> filter(n_deep > 0) |>
  mutate(lbl = sub("^Lake ", "", lake))
pb_right <- ggplot(nz9, aes(kd_par, do_late)) +
  geom_smooth(method = "lm", se = TRUE, colour = PAL_RED, fill = PAL_PEACH, alpha = 0.32, linewidth = 0.8) +
  geom_point(aes(size = n_casts, fill = anox_pct), shape = 21, colour = "white", stroke = 0.55, alpha = 0.94) +
  geom_text_repel(aes(label = lbl), size = 2.4, colour = PAL_INK, fontface = "bold", box.padding = 0.25, seed = 9) +
  scale_x_log10(breaks = c(0.12, 0.2, 0.35, 0.7)) +
  scale_fill_gradientn(colours = c(PAL_BLUE, PAL_SKY, PAL_GOLD, PAL_RED), name = "Anoxia (%)") +
  scale_size_continuous(range = c(2.6, 5.8), name = "Casts") +
  labs(
    title = "Nine New Zealand volcanic lakes",
    subtitle = "ln(Kd) vs. DO: r = −0.869 (P = 0.0024)\nLOO r = −0.931 to −0.830",
    x = "PAR attenuation Kd (m⁻¹, log)", y = "Late-summer bottom DO (mg/L)"
  ) + theme(plot.title = element_text(size = 9.2), plot.subtitle = element_text(size = 7.2),
            legend.position = "bottom", legend.key.width = unit(0.55, "cm"), plot.margin = margin(6, 6, 6, 10))

pb <- wrap_elements(panel = (pb_left | pb_right)) +
  labs(tag = "b") + theme(plot.tag = element_text(size = 12.5, face = "bold", colour = PAL_INK))

# Panel c: Multi-archive fixed-effects odds ratios (Northern L1, NZ 36-cluster sensitivity, US 5-state fish kills + WI pathogen control)
l1 <- v11("l1_strata") |> filter(feature == "water_hw_surf") |>
  transmute(
    archive = "Northern L1 profiles\n(within lake-month)",
    lbl = c("H20 < 1 m (201 strata)", "H17 < 1 m (221 strata)", "Bottom DO < 1 mg/L (303)")[match(outcome, c("Obs_H20_Collapse", "Obs_H17_Collapse", "Obs_Bottom_Anoxia_1mg"))],
    group = "Surface water HW", est = or_val, lo = or_lo, hi = or_hi
  )

nz_fe <- v11("nz_fe_logit_clean") |> filter(analysis == "FE_logit_cluster_hy") |>
  transmute(
    archive = "NZ deep casts\n(36 lake-hydroyear clusters)",
    lbl = recode(predictor, z_days_since_winter = "Days since winter (per SD)", z_t2m_anom_7d = "7-d air anomaly (per SD)", water_hw = "Single-cast surf. T (>90th)"),
    group = recode(outcome, anoxic = "DO < 1 mg/L", hypoxic = "DO < 3 mg/L"),
    est = estimate, lo = lo, hi = hi
  )

us_k <- v11("us_kills") |> filter(subset %in% c("PeakStrat_5States_Hygienic_JulSep", "WI_Pathogen_Infectious_NegativeControl")) |>
  transmute(
    archive = "US 5-state fish kills\n(IA, DE, GA, MN, WI)",
    lbl = paste0(sub(" \\(.*", "", feature), " (per SD)"),
    group = ifelse(grepl("Peak", subset), "Natural Jul–Sep (n = 201)", "WI pathogen control"),
    est = or_val, lo = or_lo, hi = or_hi
  )

fe_all <- bind_rows(l1, nz_fe, us_k) |>
  mutate(archive = factor(archive, levels = c("Northern L1 profiles\n(within lake-month)", "NZ deep casts\n(36 lake-hydroyear clusters)", "US 5-state fish kills\n(IA, DE, GA, MN, WI)")))

pc <- ggplot(fe_all, aes(est, lbl, colour = group)) +
  geom_vline(xintercept = 1, linetype = "dashed", colour = PAL_INK, linewidth = 0.45) +
  geom_pointrange(aes(xmin = lo, xmax = hi), position = position_dodge(0.50), linewidth = 0.58, size = 0.52, orientation = "y") +
  facet_wrap(~archive, scales = "free", ncol = 1) +
  scale_x_log10(breaks = c(0.3, 0.5, 1.0, 2.0, 5.0, 10.0)) +
  scale_colour_manual(values = c(
    "Surface water HW" = PAL_BLUE,
    "DO < 1 mg/L" = PAL_RED, "DO < 3 mg/L" = PAL_GOLD,
    "Natural Jul–Sep (n = 201)" = PAL_BLUE, "WI pathogen control" = PAL_PEACH
  ), name = NULL) +
  labs(
    tag = "c",
    title = "Cross-continental fixed-effects & case-crossover odds ratios",
    subtitle = "Winter clock dominates NZ deep anoxia (OR 4.10 / 6.92 per SD)\n95% CIs: NZ lake-hydroyear clustered; L1 & US imported case-crossover",
    x = "Odds ratio (95% confidence interval, log scale)", y = NULL
  ) + guides(colour = guide_legend(nrow = 2))

# Panel d: Swedish 100-split paired CV violin-boxplot (126 lakes) + 345-lake catch-rate slopes
sw_cv <- v11("sweden_cv_clean") |>
  filter(endpoint == "lost_cold", scheme == "stratified", model %in% c("depth", "depth_TP_TOC", "climate")) |>
  mutate(model = factor(model, levels = c("depth", "depth_TP_TOC", "climate"),
                        labels = c("Max depth\nonly", "Depth + TP\n+ TOC", "Climate\nonly")))

pd_top <- ggplot(sw_cv, aes(model, auc, fill = model, colour = model)) +
  geom_hline(yintercept = 0.5, linetype = "dashed", colour = PAL_MUTED, linewidth = 0.4) +
  geom_violin(alpha = 0.34, width = 0.80, linewidth = 0.45, trim = FALSE) +
  geom_boxplot(width = 0.18, fill = "white", colour = PAL_INK, outlier.shape = NA, linewidth = 0.45) +
  geom_jitter(width = 0.11, size = 1.0, alpha = 0.45) +
  scale_fill_manual(values = c(PAL_BLUE, PAL_RED, PAL_GOLD)) +
  scale_colour_manual(values = c(PAL_BLUE, PAL_RED, PAL_GOLD)) +
  labs(
    title = "Swedish cold-water CV (126 lakes · 100 splits)",
    subtitle = "Depth + TP + TOC gain vs. depth = +0.009 [−0.019, +0.035]",
    x = NULL, y = "Out-of-fold ROC AUC"
  ) + theme(legend.position = "none", plot.title = element_text(size = 9.2), plot.subtitle = element_text(size = 7.2))

sw_fe <- v11("sweden_fe") |> filter(grepl("silent_anom_p[35]", feature)) |>
  mutate(
    label = paste(ifelse(grepl("^mjja", feature), "May–Aug", "Jun–Aug"), ifelse(grepl("p3", feature), "3-yr prior", "5-yr prior"))
  ) |> distinct(label, .keep_all = TRUE)

pd_bot <- ggplot(sw_fe, aes(beta, label)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = PAL_INK, linewidth = 0.45) +
  geom_pointrange(aes(xmin = lo, xmax = hi), colour = PAL_RED, linewidth = 0.65, size = 0.6, orientation = "y") +
  labs(
    title = "Swedish cold-water catch rates (345 lakes · 1,892 obs)",
    subtitle = "Prior-summer background temperature slope (lake fixed effects)",
    x = "Slope for log catch per unit effort", y = NULL
  ) + theme(plot.title = element_text(size = 9.5), plot.subtitle = element_text(size = 7.4))

pd <- wrap_elements(panel = (pd_top / pd_bot) + plot_layout(heights = c(1.22, 0.88))) +
  labs(tag = "d") + theme(plot.tag = element_text(size = 12.5, face = "bold", colour = PAL_INK))

fig4 <- ((pa / pb) + plot_layout(heights = c(1.0, 1.05))) | ((pc / pd) + plot_layout(heights = c(1.22, 1.0)))
fig4 <- fig4 + plot_layout(widths = c(1.12, 1.0))
save_ng_fig(fig4, 4, width = 12.8, height = 10.8)
