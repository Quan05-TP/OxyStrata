source("scripts/v12_plot_common.R")
suppressPackageStartupMessages({
  library(jsonlite)
})

# Panel a & b: 600-DPI 3D surface heatmaps of Two-Stage Ventilation-Demand Sign Flip (Simstrat+AED2 & SymMix-Oxy)
g3d_sim <- raster_grob_from_png("figures/panels_3d/ng85_3d_signflip_simstrat.png")
g3d_sym <- raster_grob_from_png("figures/panels_3d/ng85_3d_signflip_symmix.png")

pa <- ggplot() +
  annotation_custom(g3d_sim, xmin = -Inf, xmax = Inf, ymin = -Inf, ymax = Inf) +
  labs(tag = "a") + theme_void() +
  theme(plot.tag = element_text(size = 12.5, face = "bold", colour = PAL_INK), plot.margin = margin(2, 2, 2, 2))

pb <- ggplot() +
  annotation_custom(g3d_sym, xmin = -Inf, xmax = Inf, ymin = -Inf, ymax = Inf) +
  labs(tag = "b") + theme_void() +
  theme(plot.tag = element_text(size = 12.5, face = "bold", colour = PAL_INK), plot.margin = margin(2, 2, 2, 2))

# Panel c: Two-Stage Inventory Decomposition Phase Plane with Marginal Densities (Ref Image 1 bottom-left!)
# X = Stage-1 Spring O2 Ventilation Gain (d_spring_o2_inv_gm2), Y = Stage-2 Isolation Drawdown Cost (d_isol_drawdown_gm2)
# 1:1 line separates Net O2 Gain (below 1:1 -> Arctic/Short-Isolation!) from Net Deoxygenation (above 1:1 -> Warm-Monomictic!)
da <- read.csv("data/ng85_phase3_3model_paired_deltas.csv", stringsAsFactors = FALSE) |>
  filter(model == "Simstrat_AED2", scenario == "WINT_WARM_4C", fsed_mmol == -40) |>
  mutate(
    reg_f = factor(
      regime,
      levels = c("Temperate_Boreal_Seasonal_Ice", "Arctic_Subarctic_Short_Isolation", "High_Alpine_Long_Ice", "Marginal_Ice_Warm_Monomictic"),
      labels = c("Temp / Boreal (n=70)", "Arctic / Subarctic (n=30)", "High-Alpine (n=20)", "Marg.-ice / Warm-Mono (n=30)")
    )
  ) |>
  filter(is.finite(d_spring_o2_inv_gm2), is.finite(d_isol_drawdown_gm2))

REG_COLS <- c(
  "Temp / Boreal (n=70)"         = PAL_BLUE,
  "Arctic / Subarctic (n=30)"    = PAL_SKY,
  "High-Alpine (n=20)"           = PAL_GOLD,
  "Marg.-ice / Warm-Mono (n=30)" = PAL_RED
)

# Clip visual frame softly to [-35, 35] so 145/150 lakes are razor sharp (disclose deep-Taupo outlier in caption)
pc_main <- ggplot(da, aes(x = d_spring_o2_inv_gm2, y = d_isol_drawdown_gm2, fill = reg_f, colour = reg_f)) +
  geom_abline(slope = 1, intercept = 0, colour = PAL_INK, linetype = "dashed", linewidth = 0.65) +
  geom_hline(yintercept = 0, colour = "#A6B2B8", linewidth = 0.35) +
  geom_vline(xintercept = 0, colour = "#A6B2B8", linewidth = 0.35) +
  annotate("text", x = 21, y = -16, label = "Ventilation > Drawdown\n(Net O2 gain: Arctic 96.7%)",
           size = 2.65, fontface = "bold", colour = PAL_BLUE, hjust = 0.5) +
  annotate("text", x = -19, y = 16, label = "Suppressed winter mixing\n(Warm-Mono: 0% spring gain)",
           size = 2.65, fontface = "bold", colour = PAL_RED, hjust = 0.5) +
  geom_point(shape = 21, size = 2.35, stroke = 0.32, alpha = 0.85, colour = "white") +
  scale_fill_manual(values = REG_COLS, name = NULL) +
  scale_colour_manual(values = REG_COLS, name = NULL) +
  coord_cartesian(xlim = c(-36, 36), ylim = c(-26, 26)) +
  labs(
    x = expression(bold("Stage 1: Spring O"[2]*" inventory gain  "*Delta*O["2,spring"]*" (g m"^-2*")")),
    y = expression(bold("Stage 2: Isolation drawdown shift  "*Delta*"Drawdown (g m"^-2*")"))
  ) +
  guides(fill = guide_legend(nrow = 2), colour = "none") +
  theme(legend.position = "bottom", legend.text = element_text(size = 7.7), plot.margin = margin(2, 4, 6, 8))

pc_top <- ggplot(da, aes(x = d_spring_o2_inv_gm2, fill = reg_f, colour = reg_f)) +
  geom_density(alpha = 0.40, linewidth = 0.4) +
  scale_fill_manual(values = REG_COLS) + scale_colour_manual(values = REG_COLS) +
  coord_cartesian(xlim = c(-36, 36)) +
  labs(
    tag = "c",
    title = "Two-stage O2 decomposition phase plane (+4 °C, Fsed = −40)",
    subtitle = "Simstrat+AED2 across 150 lakes (15 lakes outside clipped axes; dashed 1:1 = ΔO2,min = 0;\nSymMix spring-gain agreement ρ = 0.86, 140/150 sign agreement)"
  ) +
  theme_void(base_family = "Segoe UI") +
  theme(
    legend.position = "none",
    plot.tag = element_text(size = 12.5, face = "bold", colour = PAL_INK),
    plot.title = element_text(size = 10.1, face = "bold", colour = PAL_INK, margin = margin(b = 2), lineheight = 1.12),
    plot.subtitle = element_text(size = 8.0, colour = PAL_MUTED, margin = margin(b = 4), lineheight = 1.15),
    plot.title.position = "plot",
    plot.margin = margin(6, 4, 0, 8)
  )

pc_right <- ggplot(da, aes(y = d_isol_drawdown_gm2, fill = reg_f, colour = reg_f)) +
  geom_density(alpha = 0.40, linewidth = 0.4) +
  scale_fill_manual(values = REG_COLS) + scale_colour_manual(values = REG_COLS) +
  coord_cartesian(ylim = c(-26, 26)) + theme_void() + theme(legend.position = "none", plot.margin = margin(2, 4, 48, 0))

pc_comp <- wrap_elements(
  full = wrap_plots(pc_top, plot_spacer(), pc_main, pc_right, ncol = 2, widths = c(1, 0.14), heights = c(0.30, 1))
)

# Panel d: Structured Dual-Engine Heatmap across 4 Regimes x 3 Imposed Fsed Levels (Ref Image 1 middle-right!)
syn <- fromJSON("data/ng85_phase3_3model_synthesis_report.json")$ventilation_demand_sign_flip
hm_rows <- list()
regs_ord <- c("Arctic_Subarctic_Short_Isolation", "Temperate_Boreal_Seasonal_Ice", "High_Alpine_Long_Ice", "Marginal_Ice_Warm_Monomictic")
reg_lbls <- c("Arctic / Subarctic\n(short isolation)", "Temperate / Boreal\n(seasonal ice)", "High-Alpine\n(long ice)", "Marginal-ice /\nWarm-Monomictic")
names(reg_lbls) <- regs_ord

for (mod in c("SymMix_Oxy", "Simstrat_AED2")) {
  m_lbl <- ifelse(mod == "SymMix_Oxy", "SymMix", "Simstrat")
  for (fs in c("Fsed_15mmol", "Fsed_40mmol", "Fsed_80mmol")) {
    f_lbl <- sub("Fsed_", "−", sub("mmol", "", fs))
    for (rg in regs_ord) {
      x <- syn[[mod]][[fs]][[rg]]
      hm_rows[[length(hm_rows) + 1]] <- data.frame(
        regime = reg_lbls[[rg]],
        col_grp = paste0(m_lbl, "\n", f_lbl),
        stage = "Spring O2 gain\n(% lakes > 0)",
        pct_pos = 100 * x$d_spring_o2_inv_gain$frac_pos,
        txt = sprintf("%.0f%%", 100 * x$d_spring_o2_inv_gain$frac_pos),
        stringsAsFactors = FALSE
      )
      hm_rows[[length(hm_rows) + 1]] <- data.frame(
        regime = reg_lbls[[rg]],
        col_grp = paste0(m_lbl, "\n", f_lbl),
        stage = "Net summer O2\n(% lakes > 0)",
        pct_pos = 100 * x$d_net_ls_o2_inv_min$frac_pos,
        txt = sprintf("%.0f%%", 100 * x$d_net_ls_o2_inv_min$frac_pos),
        stringsAsFactors = FALSE
      )
    }
  }
}
hm_df <- bind_rows(hm_rows) |>
  mutate(
    regime = factor(regime, levels = rev(unname(reg_lbls))),
    col_grp = factor(col_grp, levels = c("SymMix\n−15", "SymMix\n−40", "SymMix\n−80", "Simstrat\n−15", "Simstrat\n−40", "Simstrat\n−80")),
    stage = factor(stage, levels = c("Spring O2 gain\n(% lakes > 0)", "Net summer O2\n(% lakes > 0)")),
    txt_col = ifelse(pct_pos > 78 | pct_pos < 22, "white", PAL_INK)
  )

pd <- ggplot(hm_df, aes(x = col_grp, y = regime, fill = pct_pos)) +
  geom_tile(colour = "white", linewidth = 0.85) +
  geom_text(aes(label = txt, colour = txt_col), size = 2.75, fontface = "bold") +
  facet_wrap(~stage, nrow = 1) +
  scale_colour_identity() +
  scale_fill_gradientn(
    colours = c(PAL_RED, PAL_PEACH, "#F7F5F2", PAL_SKY, PAL_BLUE),
    limits = c(0, 100), breaks = c(0, 25, 50, 75, 100),
    name = expression(bold("Lakes with "*Delta*O[2]*" > 0 (%)")),
    guide = guide_colourbar(barwidth = 10, barheight = 0.55, title.position = "left", title.vjust = 0.85)
  ) +
  labs(
    tag = "d",
    title = "Cross-regime × sediment-demand sign-flip matrix (+4 °C)",
    subtitle = "Complete spring O2 reversal in marginal-ice/warm-monomictic controls (0/30)\nvs. Arctic net gain (93–100% at −40/−80); Temp/Bor onset −6.0 to −7.7 d",
    x = expression(bold("Engine & imposed "*F[sed]*" (mmol O"[2]*" m"^-2*" d"^-1*")")), y = NULL
  ) +
  theme(
    axis.line = element_blank(), axis.ticks = element_blank(), panel.grid = element_blank(),
    axis.text.x = element_text(size = 7.4, face = "bold"),
    axis.text.y = element_text(size = 7.9, face = "bold"),
    legend.position = "bottom",
    plot.margin = margin(6, 12, 6, 10)
  )

fig3 <- (pa | pb) / ((pc_comp | pd) + plot_layout(widths = c(1.04, 1.15))) +
  plot_layout(heights = c(0.92, 1.10))
save_ng_fig(fig3, 3, width = 12.8, height = 10.2)
