source("scripts/v12_plot_common.R", encoding = "UTF-8")
opt <- staged("v11_s2_optics") |>
  mutate(darkness = factor(kd_min, c(0, .60, .85), c("All lakes", "≥0.60", "≥0.85")))
a <- ggplot(opt, aes(darkness, auc, group = model, colour = model, shape = model)) +
  geom_hline(yintercept = .5, colour = slate, linetype = 2, linewidth = .4) +
  geom_line(linewidth = .7) + geom_point(size = 2.7) +
  scale_colour_manual(values = c(Fused = teal, S2 = indigo, OLI = rust)) +
  scale_shape_manual(values = c(Fused = 16, S2 = 17, OLI = 15)) +
  labs(x = "Minimum field attenuation, Kd (1/m)", y = "Out-of-fold ROC AUC")
a <- panel("a", "Optical classification of dark lakes",
           "Fused, Kd ≥0.85 1/m extreme classes\n16/51 FPR (31.4%) · 16/48 FDR (33.3%)", a)
refuge <- staged("v11_nla_hurdle_clean") |> mutate(regime = factor(regime, c("Humic-Dark", "Algal-Dark")))
b <- ggplot(refuge, aes(regime, positive/n_lakes, fill = regime)) + geom_col(width = .44) +
  geom_text(aes(label = sprintf("%d/%d", positive, n_lakes)), vjust = -.55, size = 3.2) +
  scale_y_continuous(labels = scales::label_percent(), limits = c(0, .41), expand = expansion(mult = c(0, .03))) +
  scale_fill_manual(values = c(teal, rust), guide = "none") + labs(x = NULL, y = "Lakes retaining refuge")
b <- panel("b", "Refuge survival in dark extremes",
           "Lake-mean H17 >0 m at Kd ≥0.85 1/m\nFisher’s exact P = 3.76e−4", b)
cross <- staged("v11_nla_ols_clean") |> transmute(target, driver, beta, lo, hi, design = "Cross-sectional")
within <- staged("v12_nla_longitudinal_fe") |> filter(spec == "Lake_FE", opt_proxy == "ln_color", cohort == "deep_6m") |>
  select(target = outcome, matches("^(beta|lo|hi)_(chla|opt)$")) |>
  pivot_longer(-target, names_to = c(".value", "driver"), names_sep = "_") |>
  mutate(driver = recode(driver, chla = "ln_chla", opt = "ln_color"), design = "Within-lake FE")
endpoints <- c(z_th = "Thermocline (m)", H20 = "H20 (m)", H17 = "H17 (m)", t_bot = "Bottom T (°C)",
               o_bot = "Bottom DO (mg/L)", bottom_anoxia = "Anoxia (prob.)")
slope <- bind_rows(cross, within) |>
  mutate(target = factor(target, rev(names(endpoints)), rev(endpoints)), driver = recode(driver, ln_chla = "ln(Chl-a)", ln_color = "ln(Color)"))
stopifnot(nrow(slope) == 24)
c <- ggplot(slope, aes(beta, target, shape = design, colour = design)) +
  geom_vline(xintercept = 0, linetype = 2, colour = slate, linewidth = .4) +
  geom_pointrange(aes(xmin = lo, xmax = hi), orientation = "y", position = position_dodge(.45), linewidth = .5) +
  scale_shape_manual(values = c("Cross-sectional" = 16, "Within-lake FE" = 2)) +
  scale_colour_manual(values = c("Cross-sectional" = teal, "Within-lake FE" = rust)) +
  facet_wrap(~driver) + scale_x_continuous(breaks = -2:2) + labs(x = "Slope per natural-log unit (95% CI)", y = NULL)
c <- panel("c", "Between- and within-lake gradients",
           "2012–2022 repeat panel · lake-cluster t intervals\nThermocline depth: 175 lakes, 387 visits", c)
bench <- staged("v11_v5_benchmarks") |>
  filter(grepl("LCO", label) | (archive == "external" & grepl("ALL Deep", label) & !grepl("Ablated", label))) |>
  mutate(test = case_when(archive == "external" ~ "US survey", grepl("-> Europe", label) ~ "NA → EU", TRUE ~ "EU → NA"),
         model = ifelse(grepl("M2b", label), "M2b", "M2a")) |>
  pivot_longer(c(T17_O3_f1, T17_O3_prr), names_to = "metric", values_to = "value") |>
  mutate(metric = recode(metric, T17_O3_f1 = "Refuge collapse F1", T17_O3_prr = "False-safe rate"))
stopifnot(nrow(bench) == 12)
d <- ggplot(bench, aes(value, test, colour = model, shape = model)) +
  geom_point(size = 2.4, position = position_dodge(.4)) +
  scale_colour_manual(values = c(navy, rust)) + scale_shape_manual(values = c(16, 17)) +
  facet_wrap(~metric) + scale_x_continuous(limits = c(0, 100), breaks = c(0, 50, 100)) +
  labs(x = "Habitat transfer score (%)", y = NULL)
d <- panel("d", "Cross-continental habitat transfer",
           "M2a: Landsat OLI · M2b: OLI + Sentinel-2\nPredicted ≥2 m among observed H17 <1 m.", d)
plate(pair(a, b), pair(c, d, c(.55, .45)), 4, height = 6.9)
