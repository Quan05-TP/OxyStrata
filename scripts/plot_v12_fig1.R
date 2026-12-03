source("scripts/v12_plot_common.R", encoding = "UTF-8")
v <- report_values()
ice <- staged("v12_simstrat_22lakes_ice_energy_baseline")
feas <- staged("v11_seasonal_feasibility_summary") |> filter(window == "Overturn")
winter <- inner_join(ice, feas, by = "lake_id", relationship = "one-to-one") |>
  mutate(group = recode(feasibility_25, attained_primary_tolerance = "Matched (8)",
                        bracketed_outside_tolerance = "Near miss (2)", unbracketed_outside_tolerance = "Ice-sealed (12)"))
stopifnot(nrow(winter) == 22)
a <- ggplot(winter, aes(ov_ice_m, max_storage, colour = group, shape = group)) +
  geom_hline(yintercept = 25, linetype = 2, colour = slate) + geom_point(size = 2.7, alpha = .85) +
  scale_colour_manual(values = c("Matched (8)" = teal, "Near miss (2)" = slate, "Ice-sealed (12)" = rust)) +
  scale_shape_manual(values = c("Matched (8)" = 16, "Near miss (2)" = 1, "Ice-sealed (12)" = 17)) +
  labs(x = "Winter-window mean ice thickness (m)", y = "Maximum column storage (MJ/m²)") +
  theme(legend.text = element_text(size = 8))
a <- panel("a", "Gate 1  Winter ice and heat uptake",
           "Weak responders: 0.479 m median ice, 100% cover\n<6.5 MJ/m² up to +16 °C; dashed target, 25 MJ/m²", a)
sim <- staged("v12_simstrat_22lakes_isolated_pulses")
glm <- staged("v12_glm_22lakes_isolated_pulses")
lags <- c(7, 30, 90, 180, 365)
fixed <- sim |> filter(protocol == "A_isolated") |> group_by(lake_id, window) |>
  summarise(across(all_of(paste0("d_qh_", lags)), mean), .groups = "drop")
matched <- sim |> filter(protocol == "B_isolated", window %in% c("OpenMix", "Onset"),
                         as.logical(matched_025)) |> group_by(lake_id) |> filter(n_distinct(window) == 2) |> ungroup()
stopifnot(nrow(fixed) == 88, nrow(matched) == 34)
series <- bind_rows(fixed |> mutate(dose = "Fixed forcing · 22 lakes"),
                    matched |> mutate(dose = "Matched · 17 pairs")) |>
  pivot_longer(all_of(paste0("d_qh_", lags)), names_to = "lag", names_prefix = "d_qh_", values_to = "value") |>
  mutate(lag = factor(as.integer(lag), lags), window = factor(window, names(window_colours))) |>
  group_by(dose, window, lag) |> iqr_by()
shift <- position_dodge(.49)
b <- ggplot(series, aes(lag, mid, colour = window, group = window)) + zero_y() +
  geom_line(position = shift, linewidth = .48) +
  geom_linerange(aes(ymin = lo, ymax = hi), position = shift, linewidth = .55, alpha = .8) +
  geom_point(position = shift, size = 1.5) + facet_wrap(~dose) + scale_colour_manual(values = window_colours) +
  labs(x = "Days after pulse end (categorical spacing)", y = "Deep heat anomaly (MJ/m²)")
b <- panel("b", "Gate 2  Persistence of an isolated pulse",
           "Anomalies relative to control (median, IQR). At +30 d, 12/22\nOpenMix anomalies and 18/22 window contrasts are positive.", b)
contrast <- function(d) {
  d |> filter(window %in% c("OpenMix", "Onset")) |> group_by(lake_id, window) |>
    summarise(value = mean(d_qh_30), .groups = "drop") |> pivot_wider(names_from = window, values_from = value) |>
    transmute(lake_id, delta = OpenMix - Onset)
}
comparison <- inner_join(contrast(fixed), contrast(filter(glm, protocol == "A_isolated_GLM")),
                         by = "lake_id", suffix = c("_sim", "_glm")) |> left_join(ice, by = "lake_id") |>
  mutate(regime = ifelse(as.logical(has_seasonal_ice), "Seasonal (16)", "Weak / none (6)"))
c <- ggplot(comparison, aes(delta_sim, delta_glm, colour = regime, shape = regime)) +
  zero_y() + geom_vline(xintercept = 0, colour = slate, linewidth = .35) + equality_line() +
  geom_point(size = 2.3, alpha = .82) + scale_colour_manual(values = c(teal, indigo)) +
  ggrepel::geom_text_repel(data = subset(comparison, lake_id == "CH_1339"), label = "Neuchâtel",
                          seed = 1, nudge_x = -4, size = 3.2, min.segment.length = 0, show.legend = FALSE) +
  scale_shape_manual(values = c(16, 17)) + labs(colour = "Simstrat ice regime", shape = "Simstrat ice regime", x = "Simstrat v3.05 (MJ/m²)", y = "GLM v3.0.5 (MJ/m²)") +
  theme(legend.title = element_text(size = 8), legend.text = element_text(size = 8))
c <- panel("c", "Deep heat across physical models",
           sprintf("Day 30 · ρ = %s · native GLM ice in %s/22 lakes\n%s common matches: Simstrat %s / GLM %s MJ/m²\n2019 sediment: %.2f%% (%s%% from rounded means)",
                   v["Om30Rho"], v["NativeIceN"], v["CommonN"], v["SimCommonMean"], v["GlmCommonMean"],
                   as.numeric(v["SedChange"]), v["SedDisplayChange"]), c, header = .27)
biwa <- ggplot(staged("v11_biwa_annual"), aes(jfm, ob)) +
  geom_smooth(method = "lm", formula = y ~ x, se = FALSE, colour = slate, linewidth = .55) +
  geom_point(colour = navy, size = 2.4) + facet_wrap(~"Biwa KU1") +
  labs(x = "Winter air (°C)", y = "Jul–Nov min. DO (mg/L)")
nz <- staged("v11_nz_profiles_clean") |> mutate(lake = sub("^Lake ", "", lake))
profiles <- ggplot(nz, aes(do_med, z_bin, colour = season, fill = season)) +
  geom_ribbon(aes(xmin = do_q25, xmax = do_q75), orientation = "y", colour = NA, alpha = .17) +
  geom_path(linewidth = .65) + scale_y_reverse() + facet_wrap(~lake) +
  scale_x_continuous(breaks = c(0, 5, 10)) +
  scale_colour_manual(values = c("Late summer" = rust, "Winter" = teal)) +
  scale_fill_manual(values = c("Late summer" = rust, "Winter" = teal)) +
  labs(x = "Dissolved oxygen (mg/L)", y = "Depth (m)")
d <- panel("d", "Field oxygen records across hemispheres",
           "Biwa winter air and deep oxygen: ρ = −0.81, P = 0.022\nRotoiti and Rotoma: seasonal profiles, 15.0 km apart",
           pair(biwa, profiles, c(.40, .60)))
plate(pair(a, b, c(.45, .55)), pair(c, d, c(.46, .54)), 1, height = 7.3)
