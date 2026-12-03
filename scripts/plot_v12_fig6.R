source("scripts/v12_plot_common.R")

gm <- v11("global_map") |>
  mutate(
    region = recode(
      macro_v5,
      NA_East_Midwest_Canada = "Eastern NA",
      Boreal_Europe = "Boreal Europe",
      Temperate_Alpine_Europe = "Temperate Europe",
      Southern_Hemisphere_Temperate = "Southern Temp.",
      NA_West_Mountain = "Western NA",
      Asia_HighMtn_Pacific = "Asia"
    ),
    target_grp = ifelse(is_preoutcome_tp_target == 1 | is_preoutcome_tp_target == TRUE | tolower(as.character(is_preoutcome_tp_target)) == "true",
                        "Targeted (n = 317)", "Untreated (n = 405)")
  )

# Panel a: Dual-axis style regional counts + targeted relief (exact Image 4 f/i visual grammar!)
reg_sum <- gm |>
  group_by(region) |>
  summarise(
    total = n(),
    n_targ = sum(target_grp == "Targeted (n = 317)"),
    n_untr = sum(target_grp == "Untreated (n = 405)"),
    pct_targ = 100 * n_targ / total,
    mean_c17 = mean(c17_0),
    mean_dc17 = mean(dc17_tp_targeted_only),
    .groups = "drop"
  ) |>
  arrange(mean_dc17) |>
  mutate(region = factor(region, levels = region))

reg_bars <- reg_sum |>
  select(region, `Targeted (n = 317)` = n_targ, `Untreated (n = 405)` = n_untr) |>
  pivot_longer(-region, names_to = "grp", values_to = "count")

scale_k <- 20  # maps 0..16 d/yr reduction cleanly onto 0..320 count axis
pa <- ggplot() +
  geom_col(data = reg_bars, aes(region, count, fill = grp), position = position_dodge(0.76), width = 0.68, colour = "white") +
  geom_text(data = reg_bars, aes(region, count, label = count, group = grp),
            position = position_dodge(0.76), vjust = -0.35, size = 2.6, fontface = "bold", colour = PAL_INK) +
  geom_line(data = reg_sum, aes(region, abs(mean_dc17) * scale_k, group = 1, colour = "All-lake regional C17 relief (incl. 0s)"), linewidth = 0.95, linetype = "dashed") +
  geom_point(data = reg_sum, aes(region, abs(mean_dc17) * scale_k, colour = "All-lake regional C17 relief (incl. 0s)"), size = 3.2, shape = 18) +
  scale_fill_manual(values = c("Targeted (n = 317)" = PAL_RED, "Untreated (n = 405)" = PAL_SKY), name = NULL) +
  scale_colour_manual(values = c("All-lake regional C17 relief (incl. 0s)" = PAL_BLUE), name = NULL) +
  scale_y_continuous(
    limits = c(0, 360), name = "Number of lakes",
    sec.axis = sec_axis(~ . / scale_k, name = "All-lake mean C17 relief (days/yr, |ΔC17|)", breaks = seq(0, 16, 4))
  ) +
  labs(
    tag = "a",
    title = "Regional targeting counts and refuge relief (N = 722)",
    subtitle = "Frozen rule: 117 algal-dark + 200 moderate-mixed | 681/722 in N. America & Europe (incl. 337 boreal)",
    x = NULL
  ) + theme(axis.text.x = element_text(angle = 20, hjust = 1, face = "bold"),
            axis.title.y.right = element_text(colour = PAL_BLUE, face = "bold"),
            axis.text.y.right = element_text(colour = PAL_BLUE))

# Panel b: Precompute TRUE arithmetic regional means on original linear scale BEFORE sqrt transform!
gm_ord <- gm |> mutate(region = factor(region, levels = levels(reg_sum$region)))
reg_arith <- gm_ord |> group_by(region) |> summarise(arith_mean = mean(c17_0), .groups = "drop")
pb <- ggplot(gm_ord, aes(region, c17_0, fill = region, colour = region)) +
  geom_boxplot(width = 0.48, alpha = 0.34, outlier.shape = NA, linewidth = 0.48) +
  geom_jitter(width = 0.16, size = 1.0, alpha = 0.48) +
  geom_point(data = reg_arith, aes(region, arith_mean), inherit.aes = FALSE,
             shape = 23, size = 2.8, fill = "white", colour = PAL_INK, stroke = 0.65) +
  scale_fill_manual(values = PAL_6) +
  scale_colour_manual(values = PAL_6) +
  scale_y_sqrt(breaks = c(0, 10, 30, 60, 100, 150, 200)) +
  labs(
    tag = "b",
    title = "Regional baseline refuge-loss distributions",
    subtitle = "Equal-lake baseline mean C17 = 23.03 d/yr (diamonds = true arithmetic means)\nAll-lake shift = −6.15 d/yr (317 targets alone = −14.00 d/yr; untreated = 0)",
    x = NULL, y = "Baseline C17 refuge loss (days/yr, sqrt scale)"
  ) + theme(legend.position = "none", axis.text.x = element_text(angle = 20, hjust = 1, face = "bold"))

# Panels c & d: Exact piecewise-linear CMIP6 trajectories matching linear crossing interpolation 100%!
cm <- v11("cmip6")
make_cmip_panel <- function(prefix, tag, title, sub, ylab) {
  df <- cm |>
    mutate(
      scenario = recode(ssp, ssp245 = "SSP2-4.5 (intermediate)", ssp585 = "SSP5-8.5 (high emissions)"),
      u    = .data[[paste0(prefix, "_u_m")]] - .data[[paste0(prefix, "_reference")]],
      full = .data[[paste0(prefix, "_52_m")]] - .data[[paste0(prefix, "_reference")]],
      p60  = .data[[paste0(prefix, "_60")]] - .data[[paste0(prefix, "_reference")]],
      sd   = .data[[paste0(prefix, "_u_sd")]]
    )
  # Piecewise-linear interpolation (1-yr grid) so plotted crossings match linear crossing delays identically!
  dense <- df |> group_by(scenario) |> reframe({
    yr <- seq(min(year_mid), max(year_mid), by = 1)
    tibble(
      year = yr,
      u    = approx(year_mid, u,    xout = yr)$y,
      full = approx(year_mid, full, xout = yr)$y,
      p60  = approx(year_mid, p60,  xout = yr)$y,
      sd   = pmax(approx(year_mid, sd, xout = yr)$y, 0)
    )
  })
  ggplot(dense, aes(year)) +
    geom_hline(yintercept = 0, linetype = "dashed", colour = PAL_INK, linewidth = 0.45) +
    geom_ribbon(aes(ymin = u - sd, ymax = u + sd, fill = "Unmanaged ±1 GCM level SD"), alpha = 0.20) +
    geom_ribbon(aes(ymin = u - 0.5 * sd, ymax = u + 0.5 * sd, fill = "Unmanaged ±0.5 GCM level SD"), alpha = 0.34) +
    geom_ribbon(aes(ymin = full, ymax = p60, fill = "Targeted P (60–100% efficacy)"), alpha = 0.30) +
    geom_line(aes(y = u, colour = "Unmanaged mean"), linewidth = 0.95) +
    geom_line(aes(y = full, colour = "100% prescribed efficacy"), linewidth = 0.90) +
    geom_line(aes(y = p60, colour = "60% linear efficacy"), linewidth = 0.80, linetype = "dotted") +
    geom_point(data = df, aes(x = year_mid, y = u, colour = "Unmanaged mean"), size = 1.9) +
    geom_point(data = df, aes(x = year_mid, y = full, colour = "100% prescribed efficacy"), size = 1.9, shape = 17) +
    facet_wrap(~scenario) +
    scale_colour_manual(values = c("Unmanaged mean" = PAL_RED, "100% prescribed efficacy" = PAL_BLUE, "60% linear efficacy" = PAL_SKY), name = NULL) +
    scale_fill_manual(values = c("Unmanaged ±1 GCM level SD" = PAL_PEACH, "Unmanaged ±0.5 GCM level SD" = PAL_RED, "Targeted P (60–100% efficacy)" = PAL_SKY), name = NULL) +
    scale_x_continuous(breaks = c(2025, 2045, 2065, 2085, 2095)) +
    labs(tag = tag, title = title, subtitle = sub, x = "Year (decadal midpoints marked)", y = ylab) +
    guides(colour = guide_legend(nrow = 1), fill = guide_legend(nrow = 1))
}

pc <- make_cmip_panel(
  "c17", "c",
  "Projected duration of oxythermal refuge loss (2025–2095)",
  "Linear crossing of 2025 baseline delayed 24.6–41.4 yr (SSP5-8.5)\nand 53.8 yr to no crossing by 2095 (delay >70 yr, SSP2-4.5)",
  "Change from 2025 C17 (days/yr)"
)

avd_end <- cm |> group_by(ssp) |> slice_max(year_mid, n = 1) |> ungroup() |>
  mutate(lo = 100 * (1 - avd_60 / avd_u_m), hi = 100 * (1 - avd_52_m / avd_u_m))
avd_245 <- avd_end |> filter(ssp == "ssp245")
avd_585 <- avd_end |> filter(ssp == "ssp585")

pd <- make_cmip_panel(
  "avd", "d",
  "Projected hypolimnetic redox-anoxia exposure (2025–2095)",
  sprintf("2095 unmanaged-level cuts: %.1f–%.1f%% (SSP2-4.5), %.1f–%.1f%% (SSP5-8.5)\nRibbons = unmanaged GCM level spread (±0.5 / ±1.0 SD)",
          avd_245$lo, avd_245$hi, avd_585$lo, avd_585$hi),
  "Change from 2025 AVD (% vol·d/yr)"
)

bot_row <- (pc | pd) + plot_layout(guides = "collect") &
  theme(legend.position = "bottom", legend.box = "vertical", legend.spacing.y = unit(1.5, "pt"),
        legend.text = element_text(size = 8.0))
fig6 <- (pa | pb) / bot_row + plot_layout(heights = c(0.96, 1.12))
save_ng_fig(fig6, 6, width = 12.8, height = 10.8)
