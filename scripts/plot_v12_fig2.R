source("scripts/v12_plot_common.R", encoding = "UTF-8")
roots <- staged("v11_gamma_star_22lakes_multidose") |> distinct(lake_id, kd_fraction, gamma_star_h17) |>
  filter(is.finite(gamma_star_h17)) |> mutate(dose = factor(kd_fraction, c(.25, .5, 1), c("+25%", "+50%", "+100%")))
a <- ggplot(roots, aes(dose, gamma_star_h17, group = lake_id)) +
  geom_line(colour = "#8BAEAD", linewidth = .5) + geom_point(colour = teal, size = 1.6) +
  labs(x = "Increase in light attenuation (Kd)", y = "Critical elasticity (γ*)")
a <- panel("a", "Threshold stability across optical doses",
           "20 common lakes per dose pair.\nPairwise Spearman ρ = 0.922–0.934.", a)
sod <- staged("v12_simstrat_22lakes_realized_sod") |> group_by(gamma, prescribed_ratio) |>
  rename(value = realized_ratio) |> iqr_by()
b <- ggplot(sod, aes(prescribed_ratio, mid)) + equality_line() +
  geom_line(colour = teal, linewidth = .75) +
  geom_errorbar(aes(ymin = lo, ymax = hi), width = .022, colour = teal, linewidth = .65) +
  geom_point(shape = 21, fill = "white", colour = teal, stroke = 1, size = 2.6) +
  scale_x_continuous(breaks = seq(1, 1.8, .2)) + scale_y_continuous(breaks = seq(1, 1.8, .2)) +
  labs(x = expression("Prescribed demand ratio  " * 1.5^gamma), y = "Realized summer flux ratio")
b <- panel("b", "Realized versus prescribed benthic oxygen flux",
           "Temperature and oxygen availability affect AED2 uptake\nAt γ = 1.38, realized uptake falls 6.0% below prescription.", b)
blind <- staged("v11_gamma_star_unseen16_diagnostic") |>
  mutate(label = ifelse(grepl(":U0[68]_", lake_id),
                        sprintf("%s · %.1f%%", sub(".*:(U[0-9]+)_.*", "\\1", lake_id), 100 * squared_error_share), ""))
breaks <- c(.1, .3, 1, 3)
c <- ggplot(blind, aes(pred_ols, gamma_star_h17, colour = region, shape = region)) + equality_line() +
  geom_point(size = 2.6) +
  ggrepel::geom_text_repel(aes(label = label), seed = 12, size = 2.8, force = 4,
                           min.segment.length = 0, box.padding = .45, point.padding = .2, show.legend = FALSE) +
  scale_x_log10(limits = c(.05, 7), breaks = breaks) + scale_y_log10(limits = c(.05, 5), breaks = breaks) +
  scale_colour_manual(values = c(NZ = teal, US = rust)) + scale_shape_manual(values = c(NZ = 16, US = 17)) +
  labs(x = "Frozen field-input prediction (log scale)", y = "Simulated γ* (log scale)")
c <- panel("c", "Blind prediction in independent lakes",
           "ρ = 0.662 | log-R² = −0.805 (NZ +0.252, US −1.762)\nOLS 67/80 vs Depth 72/80 · labels give squared-error shares", c)
nz <- staged("v11_nz_lakes_summary_clean") |> filter(is.finite(kd_par), is.finite(do_late), n_deep > 0)
stopifnot(nrow(nz) == 9)
d <- ggplot(nz, aes(kd_par, do_late)) + scale_x_log10(breaks = c(.1, .2, .4, .8, 1.6)) +
  geom_smooth(method = "lm", formula = y ~ x, colour = slate, se = FALSE, linewidth = .6) +
  geom_point(colour = indigo, size = 2.8) +
  labs(x = "Underwater PAR attenuation (1/m, log scale)", y = "Late-season bottom DO (mg/L)")
d <- panel("d", "Light penetration and deep oxygen",
           "Underwater irradiance profiles in nine New Zealand lakes\nPearson r = −0.869, P = 0.0024 for ln(Kd)", d)
plate(pair(a, b), pair(c, d), 2, height = 6.7)
