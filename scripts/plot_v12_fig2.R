source("scripts/v12_plot_common.R")

base <- v12("simstrat_22lakes_ice_energy_baseline")
sim_i <- v12("simstrat_22lakes_isolated_pulses")
glm_i <- v12("glm_22lakes_isolated_pulses")
feas  <- v11("seasonal_feasibility_summary") |> filter(window == "Overturn")

# Build 22-lake multi-metric matrix for hierarchically clustered heatmap (Image 1 middle-right!)
sA <- sim_i |> filter(protocol == "A_isolated") |>
  group_by(lake_id, window) |> summarise(d30 = mean(d_qh_30), d90 = mean(d_qh_90), d180 = mean(d_qh_180), .groups = "drop")
gA <- glm_i |> filter(protocol == "A_isolated_GLM") |>
  group_by(lake_id, window) |> summarise(d30 = mean(d_qh_30), d90 = mean(d_qh_90), .groups = "drop")
sB <- sim_i |> filter(protocol == "B_isolated") |>
  select(lake_id, window, d_qh_30, matched_025)

sp30 <- sA |> select(lake_id, window, d30) |> pivot_wider(names_from = window, values_from = d30)
sp90 <- sA |> select(lake_id, window, d90) |> pivot_wider(names_from = window, values_from = d90)
gp30 <- gA |> select(lake_id, window, d30) |> pivot_wider(names_from = window, values_from = d30)
bp30 <- sB |> select(lake_id, window, d_qh_30) |> pivot_wider(names_from = window, values_from = d_qh_30)

mat_df <- base |>
  left_join(sp30 |> transmute(lake_id, sim_ov_on_30 = Overturn - Onset, sim_om_on_30 = OpenMix - Onset), by = "lake_id") |>
  left_join(sp90 |> transmute(lake_id, sim_ov_on_90 = Overturn - Onset), by = "lake_id") |>
  left_join(gp30 |> transmute(lake_id, glm_om_on_30 = OpenMix - Onset), by = "lake_id") |>
  left_join(bp30 |> transmute(lake_id, simB_om_on_30 = OpenMix - Onset), by = "lake_id") |>
  mutate(short_name = sub(" Lake.*", "", sub("^Lake ", "", sub(" OR$| UT$", "", sub("\\.South$", " S.", name))))) |>
  mutate(short_name = ifelse(nchar(short_name) > 15, substr(short_name, 1, 15), short_name))

metric_cols <- c("ice_days_yr", "ov_ice_m", "ov_qnet_wm2", "sim_ov_on_30", "sim_ov_on_90", "simB_om_on_30", "glm_om_on_30")
metric_lbls <- c("Ice days/yr", "Winter ice", "Winter Qnet", "Sim Ov−On 30d", "Sim Ov−On 90d", "25MJ Om−On*", "GLM Om−On 30d")

X <- scale(as.matrix(mat_df[, metric_cols]))
rownames(X) <- mat_df$short_name
colnames(X) <- metric_lbls
hc_row <- hclust(dist(X), method = "ward.D2")
hc_col <- hclust(dist(t(X)), method = "ward.D2")

ord_r <- rownames(X)[hc_row$order]
ord_c <- colnames(X)[hc_col$order]

hm_long <- as.data.frame(X) |>
  mutate(lake = rownames(X)) |>
  pivot_longer(-lake, names_to = "metric", values_to = "zval") |>
  mutate(
    lake   = factor(lake, levels = ord_r),
    metric = factor(metric, levels = ord_c),
    zclip  = pmax(pmin(zval, 2.2), -2.2)
  )

# Helper to build exact dendrogram line segments from hclust
hclust_segments <- function(hc) {
  m <- hc$merge; h <- hc$height; ord <- hc$order
  pos <- match(seq_along(ord), ord)
  n <- nrow(m)
  node_x <- numeric(n); node_y <- h
  segs <- list()
  for (i in seq_len(n)) {
    l <- m[i, 1]; r <- m[i, 2]
    xl <- if (l < 0) pos[-l] else node_x[l]
    yl <- if (l < 0) 0 else node_y[l]
    xr <- if (r < 0) pos[-r] else node_x[r]
    yr <- if (r < 0) 0 else node_y[r]
    node_x[i] <- 0.5 * (xl + xr)
    segs[[length(segs) + 1]] <- data.frame(x = c(xl, xl, xr), y = c(yl, h[i], yr), xend = c(xl, xr, xr), yend = c(h[i], h[i], h[i]))
  }
  bind_rows(segs)
}

d_row <- hclust_segments(hc_row)
d_col <- hclust_segments(hc_col)

p_dend_left <- ggplot(d_row) +
  geom_segment(aes(x = -y, y = x, xend = -yend, yend = xend), colour = PAL_INK, linewidth = 0.38) +
  scale_y_continuous(limits = c(0.5, length(ord_r) + 0.5), expand = c(0, 0)) +
  scale_x_continuous(expand = c(0.02, 0.02)) +
  theme_void() + theme(plot.margin = margin(0, 0, 0, 2))

p_dend_top <- ggplot(d_col) +
  geom_segment(aes(x = x, y = y, xend = xend, yend = yend), colour = PAL_INK, linewidth = 0.38) +
  scale_x_continuous(limits = c(0.5, length(ord_c) + 0.5), expand = c(0, 0)) +
  scale_y_continuous(expand = c(0.02, 0.02)) +
  theme_void() + theme(plot.margin = margin(2, 0, 0, 0))

p_hm_core <- ggplot(hm_long, aes(metric, lake, fill = zclip)) +
  geom_tile(colour = "white", linewidth = 0.45) +
  scale_fill_gradientn(
    colours = PAL_DIV5, limits = c(-2.2, 2.2), breaks = c(-2, -1, 0, 1, 2),
    name = "Z-score", guide = guide_colourbar(barwidth = 0.55, barheight = 8.5)
  ) +
  scale_x_discrete(expand = c(0, 0)) +
  scale_y_discrete(position = "right", expand = c(0, 0)) +
  labs(x = NULL, y = NULL) +
  theme(
    axis.line = element_blank(), axis.ticks = element_blank(), panel.grid = element_blank(),
    axis.text.x = element_text(angle = 32, hjust = 1, size = 7.6, face = "bold"),
    axis.text.y = element_text(size = 7.2),
    legend.position = "right", plot.margin = margin(0, 2, 2, 0)
  )

pa <- ((plot_spacer() | p_dend_top) + plot_layout(widths = c(0.18, 1))) /
      ((p_dend_left | p_hm_core) + plot_layout(widths = c(0.18, 1))) +
      plot_layout(heights = c(0.14, 1))
pa <- wrap_elements(panel = pa) +
  labs(
    tag = "a",
    title = "Seasonal thermal-diode matrix (22 lakes)",
    subtitle = "Ward 15/7 split groups 12 weak + 3 primary responders vs. 7 strong (*25MJ col. incl. 5 unmatched)"
  ) + theme(plot.title = element_text(size = 10.5, face = "bold", colour = PAL_INK, margin = margin(b = 2)),
            plot.subtitle = element_text(size = 7.8, colour = PAL_MUTED, margin = margin(b = 4)),
            plot.tag = element_text(size = 12.5, face = "bold", colour = PAL_INK))

# Panel b: Violin + inner boxplot + jitter across seasonal windows (Fixed A + Matched 25 MJ B)
v_a <- sA |> mutate(suite = "Fixed forcing (+4 °C × 14 d, n = 22)", val = d30)
b_ok <- sim_i |> filter(protocol == "B_isolated") |>
  mutate(matched_flag = tolower(as.character(matched_025)) == "true") |>
  select(lake_id, window, matched_flag, d_qh_30)
ok_pair <- b_ok |> filter(window %in% c("OpenMix", "Onset")) |>
  pivot_wider(id_cols = lake_id, names_from = window, values_from = matched_flag) |>
  filter(OpenMix & Onset) |> pull(lake_id)
v_b <- b_ok |> filter(lake_id %in% ok_pair) |> mutate(suite = "Matched 25 MJ/m² (17 Om–On pairs)", val = d_qh_30)

v_all <- bind_rows(v_a |> select(lake_id, window, suite, val), v_b |> select(lake_id, window, suite, val)) |>
  mutate(window = factor(window, levels = c("Overturn", "OpenMix", "August", "Onset")))

pb <- ggplot(v_all, aes(window, val, fill = window, colour = window)) +
  geom_hline(yintercept = 0, colour = PAL_INK, linetype = "dashed", linewidth = 0.42) +
  geom_violin(alpha = 0.34, width = 0.84, linewidth = 0.45, trim = FALSE) +
  geom_boxplot(width = 0.16, fill = "white", colour = PAL_INK, outlier.shape = NA, linewidth = 0.45) +
  geom_jitter(width = 0.11, size = 1.55, alpha = 0.78) +
  facet_wrap(~suite, scales = "free_y") +
  scale_fill_manual(values = WIN_COLS) +
  scale_colour_manual(values = WIN_COLS) +
  labs(
    tag = "b",
    title = "Deep heat retention across seasonal windows (+30 d)",
    subtitle = "Fixed (n = 22): Ov−On P = 4.77×10⁻⁷ | 25 MJ (17 Om–On pairs): +5.79 MJ/m², P = 1.53×10⁻⁴\nWithin 17 pairs: 7 ice-free (+8.34), 10 partial/full ice (+4.00); Ov 8/17 & Aug 12/17 matched",
    x = NULL, y = "Day-30 deep heat anomaly (MJ/m²)"
  ) +
  theme(legend.position = "none", axis.text.x = element_text(angle = 20, hjust = 1, face = "bold"))

# Panel c: Two-model cross-validation scatter (Simstrat vs GLM 3.0.5) computed dynamically from CSVs!
m_df <- mat_df |>
  mutate(regime = ifelse(has_seasonal_ice, "Simstrat seasonal ice (n = 16)", "Simstrat open/thin ice (n = 6)"))

tm_om30 <- v12("twomodel_diode_comparison") |> filter(protocol == "A_isolated_OpenMix_minus_Onset", metric == "d_qh_30")
d25_rho <- cor(m_df$sim_om_on_30[m_df$zmax >= 25], m_df$glm_om_on_30[m_df$zmax >= 25], method = "spearman")
g19_off <- glm_i |> filter(protocol == "A_isolated_GLM", target_year == 2019) |> select(lake_id, window, d_qh_own_30) |> pivot_wider(names_from = window, values_from = d_qh_own_30)
g19_on  <- glm_i |> filter(protocol == "A_isolated_GLM_sed", target_year == 2019) |> select(lake_id, window, d_qh_own_30) |> pivot_wider(names_from = window, values_from = d_qh_own_30)
s_off <- g19_off$OpenMix - g19_off$Onset
s_on  <- g19_on$OpenMix  - g19_on$Onset
s_p   <- wilcox.test(s_on - s_off, exact = TRUE)$p.value

pc_main <- ggplot(m_df, aes(sim_om_on_30, glm_om_on_30, colour = regime, fill = regime)) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "#8C9AA1", linewidth = 0.4) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "#8C9AA1", linewidth = 0.4) +
  geom_abline(slope = 1, intercept = 0, linetype = "dotted", colour = PAL_INK, linewidth = 0.45) +
  geom_smooth(aes(group = 1), method = "lm", se = TRUE, colour = PAL_INK, fill = PAL_SAND, alpha = 0.55, linewidth = 0.65) +
  geom_point(aes(size = zmax), shape = 21, colour = "white", stroke = 0.45, alpha = 0.92) +
  geom_text_repel(
    data = m_df |> filter(abs(sim_om_on_30) > 8 | abs(glm_om_on_30) > 12),
    aes(label = short_name), size = 2.5, fontface = "bold", show.legend = FALSE,
    box.padding = 0.25, max.overlaps = 12, seed = 7
  ) +
  scale_colour_manual(values = c("Simstrat open/thin ice (n = 6)" = PAL_RED, "Simstrat seasonal ice (n = 16)" = PAL_BLUE), name = NULL) +
  scale_fill_manual(values = c("Simstrat open/thin ice (n = 6)" = PAL_RED, "Simstrat seasonal ice (n = 16)" = PAL_BLUE), name = NULL) +
  scale_size_continuous(range = c(2.4, 5.4), name = "Max depth (m)") +
  labs(x = "Simstrat v3.05 OpenMix − Onset (MJ/m²)", y = "GLM v3.05 OpenMix − Onset (MJ/m²)") +
  theme(legend.position = "bottom", legend.box = "vertical", legend.text = element_text(size = 7.4))

pc_top <- ggplot(m_df, aes(sim_om_on_30, fill = regime, colour = regime)) +
  geom_density(alpha = 0.42, linewidth = 0.45) +
  scale_fill_manual(values = c("Simstrat open/thin ice (n = 6)" = PAL_RED, "Simstrat seasonal ice (n = 16)" = PAL_BLUE)) +
  scale_colour_manual(values = c("Simstrat open/thin ice (n = 6)" = PAL_RED, "Simstrat seasonal ice (n = 16)" = PAL_BLUE)) +
  theme_void() + theme(legend.position = "none", plot.margin = margin(2, 0, -2, 0))

pc_right <- ggplot(m_df, aes(glm_om_on_30, fill = regime, colour = regime)) +
  geom_density(alpha = 0.42, linewidth = 0.45) + coord_flip() +
  scale_fill_manual(values = c("Simstrat open/thin ice (n = 6)" = PAL_RED, "Simstrat seasonal ice (n = 16)" = PAL_BLUE)) +
  scale_colour_manual(values = c("Simstrat open/thin ice (n = 6)" = PAL_RED, "Simstrat seasonal ice (n = 16)" = PAL_BLUE)) +
  theme_void() + theme(legend.position = "none", plot.margin = margin(0, 2, 0, -2))

pc_grid <- (pc_top | plot_spacer()) / (pc_main | pc_right) + plot_layout(heights = c(0.18, 1), widths = c(1, 0.18))
pc <- wrap_elements(panel = pc_grid) +
  labs(
    tag = "c",
    title = "Two-model structural verification (Simstrat vs. GLM 3.0.5)",
    subtitle = sprintf("All 22 (fixed precip phase): Sim P = %.2e, GLM P = %.2e, ρ = %.3f (≥25 m: ρ = %.3f)\n2019 GLM sed. sensitivity (own zth): %+.2f → %+.2f MJ/m² (paired P = %.3f)",
                       tm_om30$simstrat_p, tm_om30$glm_p, tm_om30$cross_model_spearman, d25_rho,
                       mean(s_off), mean(s_on), s_p)
  ) + theme(plot.title = element_text(size = 10.5, face = "bold", colour = PAL_INK, margin = margin(b = 2)),
            plot.subtitle = element_text(size = 7.5, colour = PAL_MUTED, margin = margin(b = 4)),
            plot.tag = element_text(size = 12.5, face = "bold", colour = PAL_INK))

# Panel d: Grouped bar + IQR error bars of native winter surface heat fluxes (NO subtraction for HW!)
open10_base <- base |> left_join(feas |> select(lake_id, feasibility_25), by = "lake_id") |>
  filter(feasibility_25 != "unbracketed_outside_tolerance")
weak12_base <- base |> left_join(feas |> select(lake_id, feasibility_25), by = "lake_id") |>
  filter(feasibility_25 == "unbracketed_outside_tolerance")
lbl_open <- sprintf("10 open/thin-ice\n(med. %.2f m, %.0f%% ice-d)", median(open10_base$ov_ice_m), 100 * median(open10_base$ov_ice_frac))
lbl_weak <- sprintf("12 ice-sealed\n(med. %.2f m, %.0f%% ice-d)", median(weak12_base$ov_ice_m), 100 * median(weak12_base$ov_ice_frac))

flux_df <- base |>
  left_join(feas |> select(lake_id, feasibility_25), by = "lake_id") |>
  mutate(group = ifelse(feasibility_25 == "unbracketed_outside_tolerance", lbl_weak, lbl_open)) |>
  select(lake_id, group, HA = ov_ha_wm2, HW = ov_hw_wm2, HK = ov_hk_wm2, HV = ov_hv_wm2, Rad0 = ov_rad0_wm2, Qnet = ov_qnet_wm2) |>
  pivot_longer(HA:Qnet, names_to = "term", values_to = "wm2") |>
  group_by(group, term) |>
  summarise(med = median(wm2), q25 = quantile(wm2, 0.25), q75 = quantile(wm2, 0.75), .groups = "drop") |>
  mutate(term = factor(term, levels = c("HA", "HW", "Rad0", "HK", "HV", "Qnet"),
                       labels = c("LW in\n(HA)", "LW out\n(HW)", "SW pen.\n(Rad0)", "Sensible\n(HK)", "Latent\n(HV)", "Net flux\n(Qnet)")))

pd <- ggplot(flux_df, aes(term, med, fill = group)) +
  geom_hline(yintercept = 0, colour = PAL_INK, linewidth = 0.42) +
  geom_col(position = position_dodge(0.72), width = 0.64, colour = "white", linewidth = 0.3) +
  geom_errorbar(aes(ymin = q25, ymax = q75), position = position_dodge(0.72), width = 0.22, colour = PAL_INK, linewidth = 0.45) +
  scale_fill_manual(values = c(PAL_BLUE, PAL_RED), name = NULL) +
  labs(
    tag = "d",
    title = "Winter surface heat-flux partition (Ice-Cap Gate)",
    subtitle = "Medians & IQRs during winter overturn: thick ice strongly suppresses LW & turbulent coupling",
    x = NULL, y = "Water-interface heat flux (W/m²)"
  )

fig2 <- ((pa | pb) + plot_layout(widths = c(1.12, 1.0))) / ((pc | pd) + plot_layout(widths = c(1.08, 1.0))) +
  plot_layout(heights = c(1.08, 1.0))
save_ng_fig(fig2, 2, width = 12.6, height = 10.6)
