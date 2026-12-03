source("scripts/v12_plot_common.R", encoding = "UTF-8")
ratio_axis <- function(breaks) scale_x_log10(breaks = breaks, labels = scales::label_number(trim = TRUE))
reference <- geom_vline(xintercept = 1, linetype = 2, linewidth = .4, colour = slate)
l1 <- staged("v11_l1_strata") |> filter(feature == "water_hw_surf") |>
  mutate(label = recode(outcome, Obs_H17_Collapse = "H17 <1 m", Obs_H20_Collapse = "H20 <1 m",
                        Obs_Bottom_Anoxia_1mg = "Bottom DO <1 mg/L"),
         label = reorder(paste0(label, "\n", n_strata, " strata"), -n_strata))
a <- ggplot(l1, aes(or_val, label)) + reference +
  geom_pointrange(aes(xmin = or_lo, xmax = or_hi), orientation = "y", colour = teal, linewidth = .65) +
  ratio_axis(c(1, 1.2, 1.4, 1.6)) + labs(x = "Surface-heatwave odds ratio", y = NULL)
a <- panel("a", "Northern summer profiles",
           "Heatwave and reference profiles within lake–month strata\nPoints and bars show odds ratios and 95% intervals.", a)
nz <- staged("v11_nz_fe_logit_clean") |> filter(analysis %in% c("FE_logit", "FE_logit_cluster_hy")) |>
  mutate(label = recode(predictor, water_hw = "Surface temp anomaly\n(>90th)", z_days_since_winter = "Days since winter",
                        z_t2m_anom_7d = "Air anomaly"),
         outcome = recode(outcome, anoxic = "DO <1 mg/L", hypoxic = "DO <3 mg/L"),
         fit = ifelse(analysis == "FE_logit", "Primary FE logit", "Lake–hydroyear CI"))
b <- ggplot(nz, aes(estimate, label, colour = fit, shape = fit)) + reference +
  geom_pointrange(aes(xmin = lo, xmax = hi), position = position_dodge(.46), orientation = "y", linewidth = .53) +
  facet_wrap(~outcome) + scale_colour_manual(values = c(indigo, teal)) + scale_shape_manual(values = c(1, 16)) +
  ratio_axis(c(.3, 1, 3, 10)) + labs(x = "Odds ratio (log scale)", y = NULL)
b <- panel("b", "New Zealand deep casts",
           "Lake fixed effects · 36 lake–hydroyear clusters\nTime since winter and air anomaly are standardized.", b)
us <- staged("v11_us_kills") |>
  filter(subset %in% c("PeakStrat_5States_Hygienic_JulSep", "WI_Pathogen_Infectious_NegativeControl")) |>
  mutate(group = ifelse(grepl("^Peak", subset), "Natural summerkill", "Pathogen control"),
         label = recode(feature, "Hobday 5d HW (+1 SD)" = "Five-day heatwave\n(per SD)",
                        "Cum Summer HW (+1 SD)" = "Summer heat load\n(per SD)",
                        "Early Spring Advance (+1 SD)" = "Spring advance\n(per SD)"))
c <- ggplot(us, aes(or_val, label, colour = group, shape = group)) + reference +
  geom_pointrange(aes(xmin = or_lo, xmax = or_hi), position = position_dodge(.44), orientation = "y", linewidth = .55) +
  scale_colour_manual(values = c(rust, navy)) + scale_shape_manual(values = c(16, 1)) +
  ratio_axis(c(.6, .8, 1, 1.3, 1.6)) + labs(x = "Event odds ratio (log scale)", y = NULL)
c <- panel("c", "Summerkill timing in five US states",
           "201 natural events in IA, DE, GA, MN and WI\nWisconsin infectious comparison is June-weighted.", c)
se <- staged("v11_sweden_fe") |> filter(grepl("silent_anom_p[35]", feature)) |>
  mutate(label = recode(feature, jja_silent_anom_p3 = "Jun–Aug, 3 yr", jja_silent_anom_p5 = "Jun–Aug, 5 yr",
                        mjja_silent_anom_p5 = "May–Aug, 5 yr"))
slopes <- ggplot(se, aes(beta, label)) +
  geom_vline(xintercept = 0, linetype = 2, colour = slate, linewidth = .4) +
  geom_pointrange(aes(xmin = lo, xmax = hi, colour = feature == "jja_silent_anom_p5"), orientation = "y", linewidth = .65) +
  scale_colour_manual(values = c("FALSE" = slate, "TRUE" = rust), guide = "none") +
  scale_x_continuous(breaks = c(-.2, -.1, 0)) + labs(x = "Log catch/effort per °C", y = NULL)
cv <- staged("v11_sweden_cv_clean") |> filter(endpoint == "lost_cold", scheme == "stratified", model == "depth_TP_TOC")
stopifnot(nrow(cv) == 100)
inset <- ggplot(cv, aes(gain_vs_depth)) +
  geom_histogram(binwidth = .007, boundary = 0, colour = "white", linewidth = .2, fill = teal) +
  geom_vline(xintercept = 0, linetype = 2, colour = navy, linewidth = .45) +
  scale_x_continuous(breaks = c(-.03, 0, .03), labels = c("−.03", "0", "+.03")) +
  facet_wrap(~"100 splits") + labs(x = "AUC gain", y = "Splits") +
  theme(strip.text = element_text(size = 11.2), axis.title = element_text(size = 11.2), axis.text = element_text(size = 11.2))

d <- panel("d", "Swedish cold-water catch rates",
           "Per °C of prior summer air anomaly · 5-yr Jun–Aug in orange\nInset: gain from adding chemistry in 126 lakes.",
           pair(slopes, inset, c(.58, .42)))
plate(pair(a, b, c(.46, .54)), pair(c, d, c(.46, .54)), 3, height = 6.8)
