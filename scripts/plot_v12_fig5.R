source("scripts/v12_plot_common.R")

# Match the exact 910-visit / 708-lake summer deep (>=8 m, DOY 152-273) cross-sectional OLS sample!
nla_raw <- read.csv("v11_assets/nla_s2_raw/epa_nla_all4_summary.csv", check.names = FALSE)
nla_raw$doy_v <- as.integer(strftime(as.Date(nla_raw$date), format = "%j"))
nla_sub <- nla_raw |>
  filter(!is.na(H17), !is.na(chla_ugl), !is.na(color_pt), !is.na(t_surf), !is.na(o_bot), !is.na(t_bot),
         chla_ugl > 0, color_pt >= 0, z_prof_max >= 8.0, doy_v >= 152, doy_v <= 273) |>
  mutate(
    ln_chla  = log(chla_ugl),
    ln_color = log1p(color_pt),
    ratio    = color_pt / chla_ugl,
    regime   = case_when(
      !is.na(kd_secchi) & kd_secchi >= 0.85 & ratio >= median(ratio[!is.na(kd_secchi) & kd_secchi >= 0.85], na.rm = TRUE) ~ "Humic-Dark (Kd ≥ 0.85)",
      !is.na(kd_secchi) & kd_secchi >= 0.85 & ratio <  median(ratio[!is.na(kd_secchi) & kd_secchi >= 0.85], na.rm = TRUE) ~ "Algal-Dark (Kd ≥ 0.85)",
      !is.na(kd_secchi) & kd_secchi <  0.85 ~ "Clear / Moderate (Kd < 0.85)",
      TRUE ~ NA_character_
    )
  ) |>
  mutate(regime = factor(regime, levels = c("Humic-Dark (Kd ≥ 0.85)", "Algal-Dark (Kd ≥ 0.85)", "Clear / Moderate (Kd < 0.85)")))

# Panel a: Bivariate scatter with top & right marginal densities (exact 910/708 sample; top colorbar >=15 m!)
pa_main <- ggplot(nla_sub, aes(ln_chla, ln_color)) +
  geom_point(aes(fill = pmin(H17, 15)), shape = 21, colour = "white", stroke = 0.16, size = 2.05, alpha = 0.84) +
  scale_fill_gradientn(
    colours = c(PAL_RED, PAL_PEACH, PAL_SAND, PAL_SKY, PAL_BLUE),
    name = "Observed H17 (m)", breaks = c(0, 5, 10, 15), labels = c("0", "5", "10", "≥15"),
    guide = guide_colourbar(barwidth = 7.8, barheight = 0.48, title.position = "left", title.vjust = 0.85)
  ) +
  labs(x = "ln(Chlorophyll-a, μg/L)  [Algal turbidity]", y = "ln(Color + 1, Pt–Co)  [Humic CDOM]") +
  theme(legend.position = "bottom")

reg_cols <- c("Humic-Dark (Kd ≥ 0.85)" = PAL_BLUE, "Algal-Dark (Kd ≥ 0.85)" = PAL_RED, "Clear / Moderate (Kd < 0.85)" = PAL_SAND)
nla_reg <- nla_sub |> filter(!is.na(regime))

pa_top <- ggplot(nla_reg, aes(ln_chla, fill = regime, colour = regime)) +
  geom_density(alpha = 0.48, linewidth = 0.42) +
  scale_fill_manual(values = reg_cols) + scale_colour_manual(values = reg_cols) +
  theme_void() + theme(legend.position = "none", plot.margin = margin(0, 0, -4, 0))

pa_right <- ggplot(nla_reg, aes(ln_color, fill = regime, colour = regime)) +
  geom_density(alpha = 0.48, linewidth = 0.42) + coord_flip() +
  scale_fill_manual(values = reg_cols) + scale_colour_manual(values = reg_cols) +
  theme_void() + theme(legend.position = "none", plot.margin = margin(0, 0, 0, -4))

pa_grid <- (pa_top | plot_spacer()) / (pa_main | pa_right) + plot_layout(heights = c(0.18, 1), widths = c(1, 0.18))
pa <- wrap_elements(panel = pa_grid) +
  labs(
    tag = "a",
    title = "Two-dimensional optical space of US EPA NLA deep lakes",
    subtitle = sprintf("%d summer visits (≥8 m, %d lakes) | Marginals (finite Kd): Humic-Dark, Algal-Dark, Clear/Mod.",
                       nrow(nla_sub), n_distinct(nla_sub$geo_key))
  ) + theme(plot.title = element_text(size = 10.5, face = "bold", colour = PAL_INK, margin = margin(b = 2)),
            plot.subtitle = element_text(size = 7.4, colour = PAL_MUTED, margin = margin(b = 4)),
            plot.tag = element_text(size = 12.5, face = "bold", colour = PAL_INK))

# Panel b: Gradient violin + inner boxplot of extreme dark lakes (Kd >= 0.85, excluding 6 switchers: 80 Humic vs 76 Algal)
dk_raw <- read_data("r_fig4_nla_dark_lakes") |>
  filter(dark_group %in% c("Humic-Dark", "Algal-Dark"))
sw_ids <- dk_raw |> group_by(geo_key) |> summarise(nr = n_distinct(dark_group), .groups = "drop") |> filter(nr > 1) |> pull(geo_key)
dk_clean <- dk_raw |> filter(!(geo_key %in% sw_ids)) |>
  group_by(geo_key, dark_group) |>
  summarise(H17 = mean(H17, na.rm = TRUE), Tbot = mean(t_bot, na.rm = TRUE), Obot = mean(o_bot, na.rm = TRUE), .groups = "drop") |>
  mutate(regime = factor(dark_group, levels = c("Humic-Dark", "Algal-Dark"),
                         labels = c("Humic-Dark\n(26/80 H17>0)", "Algal-Dark\n(7/76 H17>0)"))) |>
  pivot_longer(c(H17, Tbot, Obot), names_to = "var", values_to = "val") |>
  mutate(var = factor(var, levels = c("H17", "Tbot", "Obot"),
                      labels = c("Cold refuge H17 (m)", "Bottom T (°C)", "Bottom DO (mg/L)")))

pb <- ggplot(dk_clean, aes(regime, val, fill = regime, colour = regime)) +
  geom_violin(alpha = 0.32, width = 0.84, linewidth = 0.45, trim = TRUE) +
  geom_boxplot(width = 0.20, fill = "white", colour = PAL_INK, outlier.shape = NA, linewidth = 0.45) +
  geom_jitter(width = 0.14, size = 1.25, alpha = 0.62) +
  facet_wrap(~var, scales = "free_y", ncol = 3) +
  scale_fill_manual(values = c(PAL_BLUE, PAL_RED)) +
  scale_colour_manual(values = c(PAL_BLUE, PAL_RED)) +
  labs(
    tag = "b",
    title = "Extreme dark lakes (Kd ≥ 0.85 m⁻¹, 6 switchers excluded)",
    subtitle = "Humic-Dark retains 3.5× higher refuge prevalence than Algal-Dark (32.5% vs. 9.2%, Fisher P = 3.76 × 10⁻⁴)",
    x = NULL, y = "Lake-level mean value"
  ) + theme(legend.position = "none", axis.text.x = element_text(size = 7.6, face = "bold"))

# Panel c: Cross-sectional (geo_key-clustered, N=847/910) vs Within-Lake Longitudinal Repeat-Cycle (2007-2022, N=200 lakes)
ols_cs <- v11("nla_ols_clean") |>
  transmute(
    design = "Cross-sectional (708 lakes, clustered)",
    outcome = recode(target, z_th = "Thermocline (m)", H20 = "H20 refuge (m)", H17 = "H17 refuge (m)",
                     t_bot = "Bottom T (°C)", o_bot = "Bottom DO (mg/L)", bottom_anoxia = "Anoxia prob."),
    driver = ifelse(driver == "ln_chla", "ln(Chl-a) [Algal]", "ln(Color) [Humic]"),
    est = beta, lo = lo, hi = hi
  )

ols_long <- v12("nla_longitudinal_fe") |>
  filter(cohort == "deep_6m", opt_proxy == "ln_color", spec == "TwoWay_Lake_Cycle_FE") |>
  select(outcome, beta_chla, lo_chla, hi_chla, beta_opt, lo_opt, hi_opt) |>
  pivot_longer(-outcome, names_to = c(".value", "drv"), names_pattern = "(beta|lo|hi)_(chla|opt)") |>
  transmute(
    design = "Within-lake 2012–2022 FE (200 repeat lakes)",
    outcome = recode(outcome, z_th = "Thermocline (m)", H20 = "H20 refuge (m)", H17 = "H17 refuge (m)",
                     t_bot = "Bottom T (°C)", o_bot = "Bottom DO (mg/L)", bottom_anoxia = "Anoxia prob."),
    driver = ifelse(drv == "chla", "ln(Chl-a) [Algal]", "ln(Color) [Humic]"),
    est = beta, lo = lo, hi = hi
  )

ols_both <- bind_rows(ols_cs, ols_long) |>
  mutate(
    outcome = factor(outcome, levels = rev(c("Thermocline (m)", "H20 refuge (m)", "H17 refuge (m)", "Bottom T (°C)", "Bottom DO (mg/L)", "Anoxia prob."))),
    design  = factor(design, levels = c("Cross-sectional (708 lakes, clustered)", "Within-lake 2012–2022 FE (200 repeat lakes)"))
  )

pc <- ggplot(ols_both, aes(est, outcome, colour = driver)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = PAL_INK, linewidth = 0.45) +
  geom_pointrange(aes(xmin = lo, xmax = hi), position = position_dodge(0.50), linewidth = 0.58, size = 0.50, orientation = "y") +
  facet_wrap(~design, scales = "free_x") +
  scale_colour_manual(values = c("ln(Chl-a) [Algal]" = PAL_RED, "ln(Color) [Humic]" = PAL_BLUE), name = NULL) +
  labs(
    tag = "c",
    title = "Cross-sectional vs. 10-yr within-lake optical gradients",
    subtitle = "Cross-sectional algal H17 = −1.36 m (P = 4.8×10⁻¹¹) vs. humic +0.01 m; zth: 847/666 (CS), 387/175 (FE)\nExploratory 3-cycle FE (200 lakes): all 12 CIs span zero (Chl vs. Color diff P = 0.31–0.98)",
    x = "Slope per unit ln predictor (95% lake-clustered CI)", y = NULL
  )

# Panel d: Satellite optical classification (OLI vs S2 vs Fused) & Cross-continental transfer audit
s2 <- v11("s2_optics") |>
  mutate(
    subset = factor(kd_min, levels = c(0, 0.6, 0.85), labels = c("All lakes", "Kd ≥ 0.60", "Kd ≥ 0.85")),
    model  = factor(model, levels = c("Fused", "S2", "OLI"), labels = c("Fused (S2+OLI)", "Sentinel-2", "Landsat OLI"))
  )

pd_left <- ggplot(s2, aes(subset, auc, colour = model, group = model)) +
  geom_hline(yintercept = 0.5, linetype = "dashed", colour = PAL_MUTED, linewidth = 0.45) +
  geom_line(linewidth = 0.85) +
  geom_point(size = 2.8) +
  scale_colour_manual(values = c("Fused (S2+OLI)" = PAL_BLUE, "Sentinel-2" = PAL_GOLD, "Landsat OLI" = PAL_RED), name = NULL) +
  scale_y_continuous(limits = c(0.40, 0.85), breaks = seq(0.4, 0.8, 0.1)) +
  labs(x = "Attenuation subset", y = "Out-of-fold ROC AUC") +
  theme(axis.text.x = element_text(size = 7.6, face = "bold"), legend.position = "bottom")

bm_labels <- c(
  "V5-M2a ZERO-SHOT EPA NLA ALL Deep US (MERRA2+Elev+OLI)",
  "V5-M2b ZERO-SHOT EPA NLA ALL Deep US (MERRA2+Elev+OLI+S2)",
  "V5-M2a (OLI) Zero-Shot LCO: Europe -> North_America",
  "V5-M2b (OLI+S2) Zero-Shot LCO: Europe -> North_America",
  "V5-M2a (OLI) Zero-Shot LCO: North_America -> Europe",
  "V5-M2b (OLI+S2) Zero-Shot LCO: North_America -> Europe"
)
bm <- v11("v5_benchmarks") |>
  filter(label %in% bm_labels) |>
  mutate(
    model = ifelse(grepl("M2a", label), "M2a (OLI)", "M2b (+S2)"),
    test  = factor(case_when(
      grepl("Europe -> North_America", label) ~ "EU → NA",
      grepl("North_America -> Europe", label) ~ "NA → EU",
      TRUE ~ "External NLA"
    ), levels = c("External NLA", "EU → NA", "NA → EU"))
  ) |>
  transmute(model, test, `False-safe (%)` = T17_O3_prr, `Collapse F1 (%)` = T17_O3_f1) |>
  pivot_longer(c(`False-safe (%)`, `Collapse F1 (%)`), names_to = "metric", values_to = "pct")

pd_right <- ggplot(bm, aes(test, pct, fill = model)) +
  geom_col(position = position_dodge(0.80), width = 0.70, colour = "white") +
  geom_text(aes(label = sprintf("%.0f", pct)), position = position_dodge(0.80),
            vjust = -0.35, size = 2.15, fontface = "bold", colour = PAL_INK) +
  facet_wrap(~metric) +
  scale_fill_manual(values = c("M2a (OLI)" = PAL_SKY, "M2b (+S2)" = PAL_RED), name = NULL) +
  scale_y_continuous(limits = c(0, 96), breaks = seq(0, 90, 30)) +
  labs(x = NULL, y = "Percent (%)") +
  theme(axis.text.x = element_text(angle = 20, hjust = 1, size = 7.4, face = "bold"), legend.position = "bottom")

pd <- wrap_elements(panel = (pd_left | pd_right) + plot_layout(widths = c(0.95, 1.15))) +
  labs(
    tag = "d",
    title = "Remote-sensing optical separation & cross-continental limits",
    subtitle = "Darkest subset (Kd ≥ 0.85, n = 102): OLI AUC = 0.440, Fused = 0.665 (31.4% FPR, 33.3% FDR)\nCross-continental collapse transfer (NA → EU): M2b F1 = 24.6% (71.4% false-safe); M2a 22.6%"
  ) + theme(plot.title = element_text(size = 10.5, face = "bold", colour = PAL_INK, margin = margin(b = 2)),
            plot.subtitle = element_text(size = 7.4, colour = PAL_MUTED, margin = margin(b = 4)),
            plot.tag = element_text(size = 12.5, face = "bold", colour = PAL_INK))

fig5 <- (pa | pb) / (pc | pd) + plot_layout(heights = c(1.05, 1.0))
save_ng_fig(fig5, 5, width = 12.8, height = 10.6)
