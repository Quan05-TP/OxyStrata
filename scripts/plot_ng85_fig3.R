source("scripts/v12_plot_common.R")
suppressPackageStartupMessages({
  library(jsonlite)
})

# Panel a & b: 600-DPI 3D surface heatmaps of Two-Stage Sign Flip (280 lakes x 3 Fsed = 840 pairs!)
g3d_sim <- raster_grob_from_png("figures/panels_3d/ng85_3d_signflip_simstrat.png")
g3d_geo <- raster_grob_from_png("figures/panels_3d/ng85_3d_signflip_geogate.png")

pa <- ggplot() +
  annotation_custom(g3d_sim, xmin = -Inf, xmax = Inf, ymin = -Inf, ymax = Inf) +
  labs(tag = "a") + theme_void() +
  theme(plot.tag = element_text(size = 12.5, face = "bold", colour = PAL_INK), plot.margin = margin(2, 2, 2, 2))

pb <- ggplot() +
  annotation_custom(g3d_geo, xmin = -Inf, xmax = Inf, ymin = -Inf, ymax = Inf) +
  labs(tag = "b") + theme_void() +
  theme(plot.tag = element_text(size = 12.5, face = "bold", colour = PAL_INK), plot.margin = margin(2, 2, 2, 2))

# Panel c: Two-Stage Inventory Decomposition Phase Plane across audited cohort (Simstrat+AED2, Fsed = -40)
syn_all <- fromJSON("data/ng90_phase3_3model_synthesis_280lakes.json")
coh3 <- read.csv("data/ng90_cohort_280lakes_global.csv", stringsAsFactors = FALSE)
n_lk3 <- nrow(coh3)
rc3 <- table(coh3$regime)
ima_sp <- syn_all$inter_model_agreement$GeoGate_Oxy_vs_Simstrat_AED2$WINT_WARM_4C$d_spring_o2_inv_gm2

reg_c_labs <- c(
  sprintf("Temp / Boreal (n=%d)", rc3[["Temperate_Boreal_Seasonal_Ice"]]),
  sprintf("Arctic / Subarctic (n=%d)", rc3[["Arctic_Subarctic_Short_Isolation"]]),
  sprintf("High-Alpine (n=%d)", rc3[["High_Alpine_Long_Ice"]]),
  sprintf("Marg.-ice / Warm-Mono (n=%d)", rc3[["Marginal_Ice_Warm_Monomictic"]])
)

da <- read.csv("data/ng90_phase3_3model_paired_deltas_280lakes.csv", stringsAsFactors = FALSE) |>
  filter(model == "Simstrat_AED2", scenario == "WINT_WARM_4C", fsed_mmol == -40) |>
  mutate(
    reg_f = factor(
      regime,
      levels = c("Temperate_Boreal_Seasonal_Ice", "Arctic_Subarctic_Short_Isolation", "High_Alpine_Long_Ice", "Marginal_Ice_Warm_Monomictic"),
      labels = reg_c_labs
    )
  ) |>
  filter(is.finite(d_spring_o2_inv_gm2), is.finite(d_isol_drawdown_gm2))

REG_COLS <- setNames(c(PAL_BLUE, PAL_SKY, PAL_GOLD, PAL_RED), reg_c_labs)

n_clip <- sum(abs(da$d_spring_o2_inv_gm2) > 36 | abs(da$d_isol_drawdown_gm2) > 26)
arc_net_pct <- 100 * syn_all$ventilation_demand_and_optical_sign_flip$Simstrat_AED2$Fsed_40mmol$Arctic_Subarctic_Short_Isolation$d_net_ls_o2_inv_min$frac_pos
wm_sp_pct <- 100 * syn_all$ventilation_demand_and_optical_sign_flip$Simstrat_AED2$Fsed_40mmol$Marginal_Ice_Warm_Monomictic$d_spring_o2_inv_gain$frac_pos

pc_main <- ggplot(da, aes(x = d_spring_o2_inv_gm2, y = d_isol_drawdown_gm2, fill = reg_f, colour = reg_f)) +
  geom_abline(slope = 1, intercept = 0, colour = PAL_INK, linetype = "dashed", linewidth = 0.65) +
  geom_hline(yintercept = 0, colour = "#A6B2B8", linewidth = 0.35) +
  geom_vline(xintercept = 0, colour = "#A6B2B8", linewidth = 0.35) +
  annotate("text", x = 20, y = -16, label = sprintf("Ventilation > Drawdown\n(Net O2 gain: Arctic %.1f%%)", arc_net_pct),
           size = 2.6, fontface = "bold", colour = PAL_BLUE, hjust = 0.5) +
  annotate("text", x = -19, y = 16, label = sprintf("Suppressed winter mixing\n(Warm-Mono: %.1f%% spring gain)", wm_sp_pct),
           size = 2.6, fontface = "bold", colour = PAL_RED, hjust = 0.5) +
  geom_point(shape = 21, size = 2.05, stroke = 0.28, alpha = 0.84, colour = "white") +
  scale_fill_manual(values = REG_COLS, name = NULL) +
  scale_colour_manual(values = REG_COLS, name = NULL) +
  coord_cartesian(xlim = c(-36, 36), ylim = c(-26, 26)) +
  labs(
    x = expression(bold("Stage 1: Spring O"[2]*" inventory gain  "*Delta*O["2,spring"]*" (g m"^-2*")")),
    y = expression(bold("Stage 2: Isolation drawdown shift  "*Delta*"Drawdown (g m"^-2*")"))
  ) +
  guides(fill = guide_legend(nrow = 2), colour = "none") +
  theme(legend.position = "bottom", legend.text = element_text(size = 7.6), plot.margin = margin(2, 4, 6, 8))

pc_top <- ggplot(da, aes(x = d_spring_o2_inv_gm2, fill = reg_f, colour = reg_f)) +
  geom_density(alpha = 0.40, linewidth = 0.4) +
  scale_fill_manual(values = REG_COLS) + scale_colour_manual(values = REG_COLS) +
  coord_cartesian(xlim = c(-36, 36)) +
  labs(
    tag = "c",
    title = sprintf("Two-stage O2 decomposition phase plane (+4 °C, %d lakes)", n_lk3),
    subtitle = sprintf("Simstrat+AED2 (Fsed = −40; %s; dashed 1:1 = ΔO2,min = 0;\nGeoGate-Oxy spring-gain agreement ρ = %.2f, %d/%d sign agreement)",
                       ifelse(n_clip == 0, sprintf("all %d lakes inside frame", n_lk3), sprintf("%d lakes outside clipped axes", n_clip)),
                       ima_sp$spearman_rho, ima_sp$n_sign_agree, ima_sp$n_sign_elig)
  ) +
  theme_void(base_family = "Segoe UI") +
  theme(
    legend.position = "none",
    plot.tag = element_text(size = 12.5, face = "bold", colour = PAL_INK),
    plot.title = element_text(size = 10.1, face = "bold", colour = PAL_INK, margin = margin(b = 2), lineheight = 1.12),
    plot.subtitle = element_text(size = 7.9, colour = PAL_MUTED, margin = margin(b = 4), lineheight = 1.15),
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

# Panel d: Dual-Engine Sign-Flip Heatmap across 4 Regimes x (3 Fsed + Optical Clear/Brown kd=0.25 vs 1.50)!
syn <- syn_all$ventilation_demand_and_optical_sign_flip
hm_rows <- list()
regs_ord <- c("Arctic_Subarctic_Short_Isolation", "Temperate_Boreal_Seasonal_Ice", "High_Alpine_Long_Ice", "Marginal_Ice_Warm_Monomictic")
reg_lbls <- c(
  sprintf("Arctic / Subarctic\n(n = %d)", rc3[["Arctic_Subarctic_Short_Isolation"]]),
  sprintf("Temperate / Boreal\n(n = %d)", rc3[["Temperate_Boreal_Seasonal_Ice"]]),
  sprintf("High-Alpine\n(n = %d)", rc3[["High_Alpine_Long_Ice"]]),
  sprintf("Marginal-ice /\nWarm-Mono (n = %d)", rc3[["Marginal_Ice_Warm_Monomictic"]])
)
names(reg_lbls) <- regs_ord

col_specs <- list(
  list(k = "Fsed_15mmol", lbl = "−15"),
  list(k = "Fsed_40mmol", lbl = "−40"),
  list(k = "Fsed_80mmol", lbl = "−80"),
  list(k = "Optical_Clear_kd025_F40", lbl = "Clr\n0.25"),
  list(k = "Optical_Brown_kd150_F40", lbl = "Brn\n1.50")
)

eng_labs <- c(sprintf("GeoGate-Oxy (%d lakes)", n_lk3), sprintf("Simstrat+AED2 (%d lakes)", n_lk3))
for (mod in c("GeoGate_Oxy", "Simstrat_AED2")) {
  m_lbl <- ifelse(mod == "GeoGate_Oxy", eng_labs[1], eng_labs[2])
  for (sp in col_specs) {
    for (rg in regs_ord) {
      x <- syn[[mod]][[sp$k]][[rg]]
      hm_rows[[length(hm_rows) + 1]] <- data.frame(
        regime = reg_lbls[[rg]],
        engine = m_lbl,
        cond = sp$lbl,
        pct_sp = 100 * x$d_spring_o2_inv_gain$frac_pos,
        pct_net = 100 * x$d_net_ls_o2_inv_min$frac_pos,
        stringsAsFactors = FALSE
      )
    }
  }
}

hm_df <- bind_rows(hm_rows) |>
  mutate(
    regime = factor(regime, levels = rev(unname(reg_lbls))),
    engine = factor(engine, levels = eng_labs),
    cond = factor(cond, levels = c("−15", "−40", "−80", "Clr\n0.25", "Brn\n1.50")),
    txt = sprintf("S:%.0f%%\nN:%.0f%%", pct_sp, pct_net),
    txt_col = ifelse(pct_net > 76 | pct_net < 22, "white", PAL_INK)
  )

pd <- ggplot(hm_df, aes(x = cond, y = regime, fill = pct_net)) +
  geom_tile(colour = "white", linewidth = 0.85) +
  geom_text(aes(label = txt, colour = txt_col), size = 2.25, fontface = "bold", lineheight = 0.96) +
  facet_wrap(~engine, nrow = 1) +
  scale_colour_identity() +
  scale_fill_gradientn(
    colours = c(PAL_RED, PAL_PEACH, "#F7F5F2", PAL_SKY, PAL_BLUE),
    limits = c(0, 100), breaks = c(0, 25, 50, 75, 100),
    name = expression(bold("Net late-summer "*Delta*O["2,min"]*" > 0 (%)")),
    guide = guide_colourbar(barwidth = 10, barheight = 0.55, title.position = "left", title.vjust = 0.85)
  ) +
  labs(
    tag = "d",
    title = "Cross-regime × demand × optical browning sign-flip matrix (+4 °C)",
    subtitle = "Cell shading: net summer % > 0 (N:); top line: Stage-1 spring % > 0 (S:) across\nFsed = −15/−40/−80 and clear (kd = 0.25) vs. brown (kd = 1.50 m⁻¹) optics",
    x = expression(bold("Imposed "*F[sed]*" (mmol m"^-2*" d"^-1*") or water clarity "*k[d]*" (m"^-1*")")), y = NULL
  ) +
  theme(
    axis.line = element_blank(), axis.ticks = element_blank(), panel.grid = element_blank(),
    axis.text.x = element_text(size = 7.2, face = "bold"),
    axis.text.y = element_text(size = 7.8, face = "bold"),
    legend.position = "bottom",
    plot.margin = margin(6, 12, 6, 10)
  )

fig3 <- (pa | pb) / ((pc_comp | pd) + plot_layout(widths = c(1.04, 1.18))) +
  plot_layout(heights = c(0.92, 1.10))
save_ng_fig(fig3, 3, width = 12.8, height = 10.2)
