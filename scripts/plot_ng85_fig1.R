source("scripts/v12_plot_common.R")
suppressPackageStartupMessages({
  library(jsonlite)
  library(maps)
})

read_wgs84_shp <- function(path) {
  v <- terra::vect(path)
  cr <- terra::crds(v)
  df <- as.data.frame(v)
  df$X <- cr[, 1]
  df$Y <- cr[, 2]
  df
}

make_raster_layer <- function(png_path, bbox) {
  g <- raster_grob_from_png(png_path)
  annotation_custom(g, xmin = bbox[1], xmax = bbox[3], ymin = bbox[2], ymax = bbox[4])
}

# Read ArcPy-generated WGS84 shapefiles & Esri raster extents
df_280   <- read_wgs84_shp("v12_gis_wgs84/ng90_cohort_280lakes_wgs84.shp")
df_probe <- read_wgs84_shp("v12_gis_wgs84/ng90_repaired_probe_139lakes_wgs84.shp")
df_p1    <- read_wgs84_shp("v12_gis_wgs84/ng85_phase1_16lakes_wgs84.shp")
df_b5    <- read_wgs84_shp("v12_gis_wgs84/ng85_phase2a_5buoys_wgs84.shp")
coh      <- read.csv("data/ng90_cohort_280lakes_global.csv", stringsAsFactors = FALSE)
# Ensure full regime strings (DBF truncates long strings cleanly; attach from CSV by row order)
df_280$regime_full    <- coh$regime
df_280$lake_name_full <- coh$lake_name
df_280$lake_id_full   <- coh$lake_id

n_lk <- nrow(coh)
n_non_useu <- sum(!as.logical(coh$is_us_or_europe))
pct_non_useu <- 100 * n_non_useu / n_lk
n_wc <- length(unique(coh$wj))
max_d <- max(coh$w_dist_km, na.rm = TRUE)
rc <- table(coh$regime)

REG_LABS <- c(
  Temperate_Boreal_Seasonal_Ice     = sprintf("Temperate / Boreal seasonal-ice (n = %d)", rc[["Temperate_Boreal_Seasonal_Ice"]]),
  Arctic_Subarctic_Short_Isolation  = sprintf("Arctic / Subarctic short-isolation (n = %d)", rc[["Arctic_Subarctic_Short_Isolation"]]),
  High_Alpine_Long_Ice              = sprintf("High-Alpine long-ice (n = %d)", rc[["High_Alpine_Long_Ice"]]),
  Marginal_Ice_Warm_Monomictic      = sprintf("Marginal-ice / Warm-monomictic (n = %d)", rc[["Marginal_Ice_Warm_Monomictic"]])
)
REG_COLS <- c(
  Temperate_Boreal_Seasonal_Ice     = PAL_BLUE,
  Arctic_Subarctic_Short_Isolation  = PAL_SKY,
  High_Alpine_Long_Ice              = PAL_GOLD,
  Marginal_Ice_Warm_Monomictic      = PAL_RED
)
df_280$regime_f <- factor(df_280$regime_full, levels = names(REG_LABS))

gis_meta <- fromJSON("v12_gis_wgs84/ng85_wgs84_metadata.json")
bb_world <- as.numeric(gis_meta$rasters$ng85_world_shaded_relief_wgs84$bbox)
bb_wi    <- as.numeric(gis_meta$rasters$ng85_sat_wisconsin_ntl_wgs84$bbox)
bb_arc   <- as.numeric(gis_meta$rasters$ng85_sat_arctic_fennoscandia_wgs84$bbox)
bb_nz    <- as.numeric(gis_meta$rasters$ng85_sat_taupo_nz_wgs84$bbox)

world_poly <- map_data("world")
zoom_rings <- data.frame(
  region = c("b: NTL-LTER WI", "c: Arctic 69°N", "d: Lake Taupō"),
  cx = c(-89.67, 21.05, 175.91),
  cy = c(46.03, 69.17, -38.81)
)

# Panel a: Global WGS84 ArcPy map of 280-lake globally balanced cohort (52.1% non-US/EU) + 139 probe + 16 Phase-1 + 5 HF buoys
pa <- ggplot() +
  make_raster_layer("v12_gis_wgs84/ng85_world_shaded_relief_wgs84.png", bb_world) +
  geom_polygon(data = world_poly, aes(long, lat, group = group), fill = NA, colour = "#7D8C94", linewidth = 0.16, alpha = 0.55) +
  geom_point(data = df_probe, aes(X, Y), shape = 22, fill = NA, colour = "#1C2B33", stroke = 0.42, size = 2.0, alpha = 0.72) +
  geom_point(data = df_280, aes(X, Y, fill = regime_f), shape = 21, colour = "white", stroke = 0.24, size = 2.05, alpha = 0.92) +
  geom_point(data = df_p1, aes(X, Y), shape = 23, fill = PAL_PEACH, colour = PAL_INK, stroke = 0.48, size = 2.55) +
  geom_point(data = df_b5, aes(X, Y), shape = 24, fill = "white", colour = PAL_INK, stroke = 0.55, size = 2.25) +
  geom_point(data = zoom_rings, aes(cx, cy), shape = 21, fill = NA, colour = PAL_RED, stroke = 1.1, size = 5.4) +
  geom_label_repel(
    data = zoom_rings, aes(cx, cy, label = region),
    size = 2.55, fontface = "bold", colour = PAL_RED, fill = alpha("white", 0.90),
    label.padding = unit(0.13, "lines"), label.size = 0.25,
    box.padding = 0.35, min.segment.length = 0, segment.colour = PAL_RED, segment.size = 0.45, seed = 11
  ) +
  scale_fill_manual(values = REG_COLS, labels = REG_LABS, name = NULL) +
  scale_x_continuous(breaks = seq(-180, 180, 60), labels = c("180°","120°W","60°W","0°","60°E","120°E","180°"), expand = c(0, 0)) +
  scale_y_continuous(breaks = seq(-60, 60, 30), labels = c("60°S","30°S","0°","30°N","60°N"), expand = c(0, 0)) +
  coord_fixed(ratio = 1.0, xlim = c(-180, 180), ylim = c(-56, 76), expand = FALSE) +
  labs(
    tag = "a",
    title = sprintf("Audited %d-lake freshwater benchmark (%.1f%% outside US & Europe) and field anchors (EPSG:4326)", n_lk, pct_non_useu),
    subtitle = sprintf("Circles: %d exorheic lakes (%d native MERRA-2 cells, max dist %.1f km)  |  Squares: 139 probe lakes  |  Diamonds: 16 primary lakes  |  Triangles: 5 HF buoys", n_lk, n_wc, max_d),
    x = NULL, y = NULL
  ) +
  guides(fill = guide_legend(nrow = 2, override.aes = list(size = 3.0))) +
  theme(
    panel.border = element_rect(colour = "#5F7078", fill = NA, linewidth = 0.5),
    axis.line = element_blank(),
    panel.grid.major = element_line(colour = alpha("#4B5D67", 0.20), linewidth = 0.24, linetype = "dotted"),
    legend.position = "bottom",
    legend.text = element_text(size = 7.9)
  )

sat_panel <- function(png_path, bbox, xlim_v, ylim_v, pts_df, lbl_col, tag, title, sub, pt_fill) {
  ggplot() +
    make_raster_layer(png_path, bbox) +
    geom_point(data = pts_df, aes(X, Y), shape = 21, fill = pt_fill, colour = "white", stroke = 0.75, size = 2.9) +
    geom_label_repel(
      data = pts_df, aes(X, Y, label = .data[[lbl_col]]),
      size = 2.45, fontface = "bold", colour = PAL_INK, fill = alpha("white", 0.88),
      label.padding = unit(0.13, "lines"), label.size = 0.22,
      min.segment.length = 0, segment.colour = "white", segment.size = 0.45,
      box.padding = 0.28, seed = 21
    ) +
    scale_x_continuous(breaks = pretty(xlim_v, n = 3),
                       labels = function(x) ifelse(x < 0, sprintf("%.1f°W", abs(x)), sprintf("%.1f°E", x)), expand = c(0, 0)) +
    scale_y_continuous(breaks = pretty(ylim_v, n = 3),
                       labels = function(y) ifelse(y >= 0, sprintf("%.1f°N", y), sprintf("%.1f°S", abs(y))), expand = c(0, 0)) +
    coord_fixed(ratio = 1 / cos(mean(ylim_v) * pi / 180), xlim = xlim_v, ylim = ylim_v, expand = FALSE) +
    labs(tag = tag, title = title, subtitle = sub, x = NULL, y = NULL) +
    theme(
      panel.border = element_rect(colour = PAL_INK, fill = NA, linewidth = 0.55),
      axis.line = element_blank(), panel.grid = element_blank(),
      axis.text = element_text(size = 7.2),
      plot.title = element_text(size = 8.8), plot.subtitle = element_text(size = 7.2)
    )
}

pts_wi <- data.frame(X = c(-89.665, -89.701, -89.612), Y = c(46.029, 46.008, 46.002), lbl = c("Trout (32 m)", "Sparkling (18 m)", "Crystal (19 m)"))
pb <- sat_panel("v12_gis_wgs84/ng85_sat_wisconsin_ntl_wgs84.png", bb_wi, c(-90.15, -89.20), c(45.75, 46.28),
                pts_wi, "lbl", "b", "NTL-LTER Northern WI", "Temperate seasonal-ice (WGS84)", PAL_BLUE)

pts_arc <- data.frame(X = c(21.048, 20.805), Y = c(69.173, 69.045), lbl = c("WFL56 (69.2°N)", "Kilpisjärvi"))
pc <- sat_panel("v12_gis_wgs84/ng85_sat_arctic_fennoscandia_wgs84.png", bb_arc, c(20.40, 21.80), c(68.75, 69.50),
                pts_arc, "lbl", "c", "Arctic Fennoscandia", "Short-isolation ice (WGS84)", PAL_SKY)

pts_nz <- data.frame(X = c(175.908), Y = c(-38.807), lbl = c("Lake Taupō (160 m)"))
pd <- sat_panel("v12_gis_wgs84/ng85_sat_taupo_nz_wgs84.png", bb_nz, c(175.60, 176.25), c(-39.05, -38.55),
                pts_nz, "lbl", "d", "Lake Taupō, NZ", "Marginal-ice / Warm-mono (WGS84)", PAL_RED)

# Panel e: Dense 365-day focal seasonal trajectories (matched Fsed = -40 mmol/m2/d, 2019, 3 continents!)
fd <- read.csv("data/ng90_phase3_geogate_280lakes_focal_daily.csv", stringsAsFactors = FALSE) |>
  filter(fsed_mmol == -40, lake_id %in% c("NTL:TR", "HL_137999", "OLDPHY:PILLA_153:14")) |>
  mutate(
    lake_lbl = factor(
      lake_id,
      levels = c("NTL:TR", "HL_137999", "OLDPHY:PILLA_153:14"),
      labels = c("Trout Lake (46°N, US)", "Siberia HL137999 (68°N, RU)", "Lake Biwa (35°N, JP)")
    ),
    scen_f = factor(
      scenario,
      levels = c("CTRL", "WINT_WARM_4C", "SUMMER_HW5_6C"),
      labels = c("Baseline (CTRL)", "Winter–spring +4 °C", "Summer 5-d HW +6 °C (Aug 1–5)")
    )
  )

# Show dense 365-day O2 inventory (g O2 m^-2) with shaded Aug 1-5 heatwave
pe <- ggplot(fd, aes(x = doy, y = o2_inv_gm2, colour = scen_f, linetype = scen_f)) +
  annotate("rect", xmin = 213, xmax = 217, ymin = -Inf, ymax = Inf, fill = PAL_PEACH, alpha = 0.45) +
  geom_line(linewidth = 0.85, alpha = 0.94) +
  facet_wrap(~lake_lbl, nrow = 1, scales = "free_y") +
  scale_colour_manual(values = c("Baseline (CTRL)" = PAL_BLUE, "Winter–spring +4 °C" = PAL_RED, "Summer 5-d HW +6 °C (Aug 1–5)" = PAL_GOLD), name = NULL) +
  scale_linetype_manual(values = c("Baseline (CTRL)" = "solid", "Winter–spring +4 °C" = "solid", "Summer 5-d HW +6 °C (Aug 1–5)" = "22"), name = NULL) +
  scale_x_continuous(breaks = c(1, 91, 182, 274, 365), labels = c("Jan", "Apr", "Jul", "Oct", "Dec")) +
  labs(
    tag = "e",
    title = "Dense 365-day GeoGate-Oxy trajectories (2019, Fsed = −40 mmol m⁻² d⁻¹)",
    subtitle = "Earlier ice-off shifts spring O2 in seasonal-ice lakes (Trout, Siberia) while warming collapses Biwa overturning;\nAug 1–5 +6 °C summer heatwave (peach bar) leaves oxygenated deep O2 virtually unchanged",
    x = "Day of year (2019)", y = expression(bold("Hypolimnetic O"[2]*" inventory (g m"^-2*")"))
  ) +
  theme(legend.position = "bottom", strip.text = element_text(size = 8.0), plot.margin = margin(6, 14, 6, 8))

# Panel f: Exact station-year FE modeling unit matching audit report (n=262 DO, n=246 Csat; no extra averaging!)
ev_raw <- read.csv("data/ng85_phase1_events_master.csv", stringsAsFactors = FALSE) |>
  filter(network_role == "temperate_boreal_primary")

ev_do <- ev_raw |>
  filter(is.finite(iceoff_doy), is.finite(spring_do_bot)) |>
  group_by(physical_lake_id) |>
  filter(n() >= 2) |>
  mutate(
    earlier_10d = -(iceoff_doy - mean(iceoff_doy)) / 10.0,
    anom = spring_do_bot - mean(spring_do_bot)
  ) |>
  ungroup() |>
  transmute(earlier_10d, anom, metric = "Observed spring bottom DO (n=262: +0.517 mg/L per 10 d, p_lk = 0.013)")

ev_cs <- ev_raw |>
  filter(is.finite(iceoff_doy), is.finite(spring_do_csat_bot)) |>
  group_by(physical_lake_id) |>
  filter(n() >= 2) |>
  mutate(
    earlier_10d = -(iceoff_doy - mean(iceoff_doy)) / 10.0,
    anom = spring_do_csat_bot - mean(spring_do_csat_bot)
  ) |>
  ungroup() |>
  transmute(earlier_10d, anom, metric = "Thermal solubility Csat(T) (n=246: +0.0005 mg/L per 10 d, p_lk = 0.986)")

ev_long <- bind_rows(ev_do, ev_cs)

pf_main <- ggplot(ev_long, aes(x = earlier_10d, y = anom, colour = metric, fill = metric)) +
  geom_hline(yintercept = 0, colour = "#96A3AA", linetype = "dashed", linewidth = 0.4) +
  geom_vline(xintercept = 0, colour = "#96A3AA", linetype = "dashed", linewidth = 0.4) +
  geom_point(alpha = 0.48, size = 1.65) +
  geom_smooth(method = "lm", se = TRUE, alpha = 0.20, linewidth = 1.05) +
  scale_colour_manual(values = c(
    "Observed spring bottom DO (n=262: +0.517 mg/L per 10 d, p_lk = 0.013)" = PAL_BLUE,
    "Thermal solubility Csat(T) (n=246: +0.0005 mg/L per 10 d, p_lk = 0.986)" = PAL_GOLD
  ), name = NULL) +
  scale_fill_manual(values = c(
    "Observed spring bottom DO (n=262: +0.517 mg/L per 10 d, p_lk = 0.013)" = PAL_SKY,
    "Thermal solubility Csat(T) (n=246: +0.0005 mg/L per 10 d, p_lk = 0.986)" = PAL_SAND
  ), name = NULL) +
  coord_cartesian(xlim = c(-2.5, 2.5), ylim = c(-5.5, 5.5)) +
  labs(
    x = "Earlier ice-off anomaly (+10 d units)", y = expression(bold("Spring DO anomaly (mg L"^-1*")"))
  ) +
  guides(colour = guide_legend(nrow = 2), fill = guide_legend(nrow = 2)) +
  theme(legend.position = "bottom", legend.text = element_text(size = 7.4), plot.margin = margin(4, 4, 6, 8))

pf_top <- ggplot(ev_do, aes(x = earlier_10d)) +
  geom_density(fill = PAL_SKY, colour = PAL_BLUE, alpha = 0.55, linewidth = 0.5) +
  coord_cartesian(xlim = c(-2.5, 2.5)) +
  labs(
    tag = "f",
    title = "Spring DO rises without detectable solubility shift",
    subtitle = "Station-year anomalies across NTL-LTER WI, US L1 & Finland;\nearlier ice-off associates with higher DO saturation (+4.45 pp per 10 d, n=246)"
  ) +
  theme_void(base_family = "Segoe UI") +
  theme(
    plot.tag = element_text(size = 12.5, face = "bold", colour = PAL_INK),
    plot.title = element_text(size = 10.1, face = "bold", colour = PAL_INK, margin = margin(b = 2), lineheight = 1.12),
    plot.subtitle = element_text(size = 8.0, colour = PAL_MUTED, margin = margin(b = 6), lineheight = 1.15),
    plot.title.position = "plot",
    plot.margin = margin(6, 4, 4, 8)
  )
pf_right <- ggplot(ev_long, aes(y = anom, fill = metric, colour = metric)) +
  geom_density(alpha = 0.45, linewidth = 0.45) +
  scale_fill_manual(values = c(PAL_BLUE, PAL_GOLD)) + scale_colour_manual(values = c(PAL_BLUE, PAL_GOLD)) +
  coord_cartesian(ylim = c(-5.5, 5.5)) + theme_void() + theme(legend.position = "none", plot.margin = margin(2, 4, 48, 0))

pf_comp <- wrap_elements(
  full = wrap_plots(pf_top, plot_spacer(), pf_main, pf_right, ncol = 2, widths = c(1, 0.14), heights = c(0.32, 1))
)

bot_row <- (pe | pf_comp) + plot_layout(widths = c(1.26, 1.02))

fig1 <- (pa / (pb | pc | pd) / bot_row) + plot_layout(heights = c(1.30, 0.78, 1.08))
save_ng_fig(fig1, 1, width = 12.4, height = 11.0)
