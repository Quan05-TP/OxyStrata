source("scripts/v12_plot_common.R")

# Panel a: 600-DPI 3D optical-oxygen trade-off surface
pa <- ggdraw() + draw_grob(raster_grob_from_png("figures/panels_3d/v12_3d_gamma_h17_surface.png")) +
  labs(tag = "a") + theme(plot.tag = element_text(size = 12.5, face = "bold", colour = PAL_INK))

# Panel b: Realized vs Prescribed SOD ratio across gamma (dense ribbons + 22 lakes) & multi-dose gamma* stability
sod <- v12("simstrat_22lakes_realized_sod")
sod_q <- sod |> group_by(gamma) |>
  summarise(
    presc = first(prescribed_ratio),
    med = median(realized_ratio, na.rm = TRUE),
    q10 = quantile(realized_ratio, 0.10, na.rm = TRUE),
    q25 = quantile(realized_ratio, 0.25, na.rm = TRUE),
    q75 = quantile(realized_ratio, 0.75, na.rm = TRUE),
    q90 = quantile(realized_ratio, 0.90, na.rm = TRUE),
    .groups = "drop"
  )

pb <- ggplot(sod_q, aes(gamma)) +
  geom_ribbon(aes(ymin = q10, ymax = q90, fill = "Realized benthic flux (10–90%)"), alpha = 0.22) +
  geom_ribbon(aes(ymin = q25, ymax = q75, fill = "Realized benthic flux (IQR)"), alpha = 0.40) +
  geom_line(aes(y = presc, colour = "Prescribed Fsed_oxy ratio (1.5^γ)"), linetype = "dashed", linewidth = 0.85) +
  geom_line(aes(y = med, colour = "Realized AED2 OXY_sed_oxy median"), linewidth = 0.95) +
  geom_point(aes(y = med, colour = "Realized AED2 OXY_sed_oxy median"), size = 2.4) +
  geom_point(aes(y = presc, colour = "Prescribed Fsed_oxy ratio (1.5^γ)"), shape = 21, fill = "white", size = 2.4, stroke = 0.8) +
  scale_colour_manual(values = c("Prescribed Fsed_oxy ratio (1.5^γ)" = PAL_RED, "Realized AED2 OXY_sed_oxy median" = PAL_BLUE), name = NULL) +
  scale_fill_manual(values = c("Realized benthic flux (10–90%)" = PAL_SKY, "Realized benthic flux (IQR)" = PAL_BLUE), name = NULL) +
  scale_x_continuous(breaks = c(0, 0.25, 0.50, 0.85, 1.38)) +
  labs(
    tag = "b",
    title = "Realized vs. prescribed benthic oxygen flux (+50% Kd)",
    subtitle = sprintf("At γ = 1.38: realized median %.3f vs. prescribed %.3f (−%.1f%%; T + hypoxia feedback)\nCross-dose γ* rank stability across +25%% / +50%% / +100%% Kd: Spearman ρ = 0.922–0.934",
                       sod_q$med[sod_q$gamma == 1.38], sod_q$presc[sod_q$gamma == 1.38],
                       100 * (1 - sod_q$med[sod_q$gamma == 1.38] / sod_q$presc[sod_q$gamma == 1.38])),
    x = "Prescribed sediment-demand elasticity (γ)",
    y = "Perturbed / baseline summer SOD ratio"
  ) +
  guides(colour = guide_legend(nrow = 2), fill = guide_legend(nrow = 2))

# Panel c: 16-lake held-out cross-hemisphere blind validation scatter with marginal densities (Image 1 bottom-left!)
diag16 <- v11("gamma_star_unseen16_diagnostic") |>
  mutate(
    reg_lbl = ifelse(region == "NZ", "New Zealand SH (n = 8, log-R² = +0.252)", "United States NH (n = 8, log-R² = −1.762)"),
    short_lbl = ifelse(grepl(":U0[678]_", lake_id), sub(".*:(U0[678])_.*", "\\1", lake_id),
                ifelse(name %in% c("Lake Taupo", "Lake Rotoiti"), sub("^Lake ", "", name), ""))
  )

pc_main <- ggplot(diag16, aes(pred_ols, gamma_star_h17, colour = reg_lbl, fill = reg_lbl, shape = reg_lbl)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = PAL_INK, linewidth = 0.5) +
  geom_point(aes(size = squared_error_share * 100), colour = "white", stroke = 0.55, alpha = 0.92) +
  geom_text_repel(
    data = diag16 |> filter(short_lbl != ""),
    aes(label = short_lbl), size = 2.8, fontface = "bold", show.legend = FALSE,
    box.padding = 0.32, segment.size = 0.35, seed = 11
  ) +
  scale_x_log10(breaks = c(0.1, 0.3, 1.0, 3.0), limits = c(0.055, 4.5)) +
  scale_y_log10(breaks = c(0.1, 0.3, 0.5, 0.8), limits = c(0.075, 0.95)) +
  scale_colour_manual(values = c(PAL_BLUE, PAL_RED), name = NULL) +
  scale_fill_manual(values = c(PAL_BLUE, PAL_RED), name = NULL) +
  scale_shape_manual(values = c(21, 24), name = NULL) +
  scale_size_continuous(range = c(2.8, 6.2), name = "Error share (%)") +
  labs(x = "Frozen OLS prediction γ̂* (log scale)", y = "Simulated γ* (log scale)") +
  guides(colour = guide_legend(ncol = 1), fill = guide_legend(ncol = 1), shape = guide_legend(ncol = 1), size = guide_legend(nrow = 1)) +
  theme(legend.position = "bottom", legend.box = "vertical", legend.text = element_text(size = 7.3))

pc_top <- ggplot(diag16, aes(pred_ols, fill = reg_lbl, colour = reg_lbl)) +
  geom_density(alpha = 0.42, linewidth = 0.42) + scale_x_log10(limits = c(0.055, 4.5)) +
  scale_fill_manual(values = c(PAL_BLUE, PAL_RED)) + scale_colour_manual(values = c(PAL_BLUE, PAL_RED)) +
  theme_void() + theme(legend.position = "none", plot.margin = margin(2, 0, -2, 0))

pc_right <- ggplot(diag16, aes(gamma_star_h17, fill = reg_lbl, colour = reg_lbl)) +
  geom_density(alpha = 0.42, linewidth = 0.42) + scale_x_log10(limits = c(0.075, 0.95)) + coord_flip() +
  scale_fill_manual(values = c(PAL_BLUE, PAL_RED)) + scale_colour_manual(values = c(PAL_BLUE, PAL_RED)) +
  theme_void() + theme(legend.position = "none", plot.margin = margin(0, 2, 0, -2))

pc_grid <- (pc_top | plot_spacer()) / (pc_main | pc_right) + plot_layout(heights = c(0.18, 1), widths = c(1, 0.18))
pc <- wrap_elements(panel = pc_grid) +
  labs(
    tag = "c",
    title = "16-lake held-out blind validation from field inputs",
    subtitle = "Overall Spearman ρ = 0.662, blind log-R² = −0.805\nBubble size = share of squared log error (U08 + U06 + U07 = 66.2%)"
  ) + theme(plot.title = element_text(size = 10.5, face = "bold", colour = PAL_INK, margin = margin(b = 2)),
            plot.subtitle = element_text(size = 7.6, colour = PAL_MUTED, margin = margin(b = 4)),
            plot.tag = element_text(size = 12.5, face = "bold", colour = PAL_INK))

# Panel d: Multi-rule comparison (violin-box of log residuals + within-dose discrimination AUC)
res_long <- diag16 |>
  transmute(
    lake_id, region,
    `Frozen OLS`   = log(pred_ols / gamma_star_h17),
    `Depth only`   = log(pred_depth / gamma_star_h17),
    `Constant 0.25` = log(pred_constant / gamma_star_h17)
  ) |>
  pivot_longer(-c(lake_id, region), names_to = "rule", values_to = "log_err") |>
  mutate(rule = factor(rule, levels = c("Frozen OLS", "Depth only", "Constant 0.25")))

pd_left <- ggplot(res_long, aes(rule, log_err, fill = rule, colour = rule)) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = PAL_INK, linewidth = 0.42) +
  geom_violin(alpha = 0.34, width = 0.82, linewidth = 0.45, trim = FALSE) +
  geom_boxplot(width = 0.18, fill = "white", colour = PAL_INK, outlier.shape = NA, linewidth = 0.45) +
  geom_jitter(width = 0.11, size = 1.65, alpha = 0.82) +
  scale_fill_manual(values = c(PAL_RED, PAL_BLUE, PAL_GOLD)) +
  scale_colour_manual(values = c(PAL_RED, PAL_BLUE, PAL_GOLD)) +
  labs(x = NULL, y = "Log threshold error ln(γ̂* / γ*)") +
  theme(legend.position = "none", axis.text.x = element_text(angle = 18, hjust = 1, face = "bold", size = 7.8))

blind_tbl <- v11("gamma_star_unseen16_blind")
calc_auc <- function(y_pos, score) {
  r <- rank(score); n1 <- sum(y_pos); n0 <- sum(!y_pos)
  (sum(r[y_pos]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
b25 <- blind_tbl |> filter(abs(gamma - 0.25) < 1e-6)
b50 <- blind_tbl |> filter(abs(gamma - 0.50) < 1e-6)
auc_df <- data.frame(
  dose = factor(rep(c("Fixed γ = 0.25", "Fixed γ = 0.50", "All 80 signs (frac.)"), each = 2),
                levels = c("Fixed γ = 0.25", "Fixed γ = 0.50", "All 80 signs (frac.)")),
  rule = factor(rep(c("Frozen OLS", "Depth only"), 3), levels = c("Frozen OLS", "Depth only")),
  val  = c(calc_auc(b25$d_h17 > 0, b25$pred_ols), calc_auc(b25$d_h17 > 0, b25$pred_depth),
           calc_auc(b50$d_h17 > 0, b50$pred_ols), calc_auc(b50$d_h17 > 0, b50$pred_depth),
           sum(diag16$ols_correct) / sum(diag16$n_signs), sum(diag16$depth_correct) / sum(diag16$n_signs))
)
stopifnot(all(is.finite(auc_df$val)))
pd_right <- ggplot(auc_df, aes(dose, val, fill = rule)) +
  geom_col(position = position_dodge(0.72), width = 0.62, colour = "white") +
  geom_text(aes(label = sprintf("%.3f", val)), position = position_dodge(0.72), vjust = -0.35, size = 2.35, fontface = "bold", colour = PAL_INK) +
  scale_fill_manual(values = c("Frozen OLS" = PAL_RED, "Depth only" = PAL_BLUE), name = NULL) +
  scale_y_continuous(limits = c(0, 1.07), breaks = c(0, 0.25, 0.50, 0.75, 1.00)) +
  labs(x = NULL, y = "ROC AUC / sign fraction") +
  theme(axis.text.x = element_text(angle = 18, hjust = 1, face = "bold", size = 7.4), legend.position = "bottom")

pd_comb <- (pd_left | pd_right) + plot_layout(widths = c(1.0, 1.05))
pd <- wrap_elements(panel = pd_comb) +
  labs(
    tag = "d",
    title = "Blind residual distribution & within-dose discrimination",
    subtitle = "OLS outperforms depth at fixed γ = 0.25/0.50 (AUC 0.795/0.833 vs. 0.372/0.635)\ndespite overall sign gap (67 vs. 72/80, paired sign-flip P = 0.307)"
  ) + theme(plot.title = element_text(size = 10.5, face = "bold", colour = PAL_INK, margin = margin(b = 2)),
            plot.subtitle = element_text(size = 7.5, colour = PAL_MUTED, margin = margin(b = 4)),
            plot.tag = element_text(size = 12.5, face = "bold", colour = PAL_INK))

fig3 <- (pa | pb) / (pc | pd) + plot_layout(heights = c(1.0, 1.08))
save_ng_fig(fig3, 3, width = 12.6, height = 10.4)
