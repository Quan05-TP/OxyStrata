source("scripts/v12_plot_common.R", encoding = "UTF-8")
lakes <- staged("v11_global_map")
stopifnot(nrow(lakes) == 722, sum(as.logical(lakes$is_preoutcome_tp_target)) == 317)
land <- map_data("world")
a <- ggplot() + geom_polygon(data = land, aes(long, lat, group = group), colour = NA, fill = "#DCE3E2") +
  geom_point(data = arrange(lakes, c17_0), aes(lon, lat, colour = c17_0), alpha = .86, size = 1.2) +
  coord_fixed(xlim = c(-180, 180), ylim = c(-64, 76), expand = FALSE, ratio = 1.15) +
  scale_colour_gradientn(colours = c("#9ACDC1", teal, navy, indigo, "#B74226"), transform = "sqrt",
                         breaks = c(0, 10, 40, 90), name = "Baseline C17 (days/yr)",
                         guide = guide_colourbar(display = "rectangles", theme = theme(legend.key.width = grid::unit(95, "pt"),
                                                            legend.key.height = grid::unit(5, "pt"),
                                                            legend.title.position = "top"))) +
  labs(x = NULL, y = NULL) + theme(axis.text = element_blank(), panel.grid = element_blank(),
                                  legend.title = element_text(size = 8.5), panel.background = element_rect(fill = "#F5F8F8", colour = NA))
a <- panel("a", "Global distribution of refuge loss",
           "722 lakes · equal-lake baseline 23.03 days/yr\nSouthernmost sites: South Orkney Islands, 60.69° S", a)
regions <- lakes |> group_by(macro_v5) |> summarise(delta = mean(dc17_tp_targeted_only), n = n(), .groups = "drop") |>
  mutate(region = recode(macro_v5, Asia_HighMtn_Pacific = "Asia / Pacific", Boreal_Europe = "Boreal Europe",
                         NA_East_Midwest_Canada = "Eastern N. America", NA_West_Mountain = "Western N. America",
                         Southern_Hemisphere_Temperate = "Southern temperate", Temperate_Alpine_Europe = "Temperate Europe"),
         label = reorder(paste0(region, " (", n, ")"), -delta))
b <- ggplot(regions, aes(delta, label)) +
  geom_segment(aes(x = 0, xend = delta, yend = label), linewidth = 1.2, colour = "#B4D3CE") +
  geom_point(colour = teal, size = 2.5) + labs(x = "Mean change in C17 (days/yr)", y = NULL)
b <- panel("b", "Regional phosphorus targeting",
           "117 algal-dark + 200 mixed at/above median opt_log_rr\nKd ×0.67, optics shift; sediment demand ×0.5\nEqual-lake change: −6.15 d/yr", b, header = .28)
cmip <- staged("v11_cmip6")
trajectory <- function(key, axis) {
  d <- cmip |> transmute(year_mid, ssp = recode(ssp, ssp245 = "SSP2-4.5", ssp585 = "SSP5-8.5"),
                         ref = .data[[paste0(key, "_reference")]],
                         unmanaged = .data[[paste0(key, "_u_m")]] - ref, sd = .data[[paste0(key, "_u_sd")]],
                         full = .data[[paste0(key, "_52_m")]] - ref, partial = .data[[paste0(key, "_60")]] - ref)
  ggplot(d, aes(year_mid, unmanaged)) +
    geom_ribbon(aes(ymin = unmanaged - sd, ymax = unmanaged + sd), fill = "#D5DCDD") +
    geom_ribbon(aes(ymin = full, ymax = partial), fill = "#BADBD5") + zero_y() +
    geom_line(linewidth = .7, colour = navy) +
    geom_line(aes(y = partial), colour = teal, linetype = 2, linewidth = .62) +
    geom_line(aes(y = full), colour = teal, linewidth = .72) + facet_wrap(~ssp) +
    scale_x_continuous(breaks = c(2025, 2055, 2095)) + labs(x = "Decadal midpoint", y = axis) + theme(panel.spacing.x = grid::unit(18, "pt"))
}
c <- panel("c", "Duration of cold-refuge collapse",
           "Navy: unmanaged mean, grey: ±1 SD of absolute levels\nTeal: 60% scaled benefit (dashed) to full efficacy (solid)",
           trajectory("c17", "Change in C17 (days/yr)"))
d <- panel("d", "Hypolimnetic anoxic exposure",
           "Archived five-model ensemble summaries, centred on 2025.\nGrey: SD of levels. Teal: 60–100% prescribed efficacy.",
           trajectory("avd", "Change in AVD (% volume · days/yr)"))
plate(pair(a, b), pair(c, d), 5, height = 6.4)
