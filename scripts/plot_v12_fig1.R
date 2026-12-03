source("scripts/v12_plot_common.R")

# Read arcpy-generated WGS84 (EPSG:4326) shapefiles via terra (zero sf/GDAL conflict)
read_wgs84_shp <- function(path) {
  v <- terra::vect(path)
  cr <- terra::crds(v)
  df <- as.data.frame(v)
  df$X <- cr[, 1]
  df$Y <- cr[, 2]
  df
}

df_722 <- read_wgs84_shp("v12_gis_wgs84/global_722_lakes_wgs84.shp")
df_22  <- read_wgs84_shp("v12_gis_wgs84/pde_22_lakes_wgs84.shp")
df_16  <- read_wgs84_shp("v12_gis_wgs84/unseen_16_lakes_wgs84.shp")
df_nz  <- read_wgs84_shp("v12_gis_wgs84/nz_lakes_wgs84.shp")

# Helper to plot a WGS84 raster basemap cleanly in ggplot2
make_raster_layer <- function(png_path, bbox) {
  g <- raster_grob_from_png(png_path)
  annotation_custom(g, xmin = bbox[1], xmax = bbox[3], ymin = bbox[2], ymax = bbox[4])
}

# Panel a: Global WGS84 (EPSG:4326) study network over real Esri World Shaded Relief
world_poly <- map_data("world")
zoom_boxes <- data.frame(
  region = c("Swiss Alpine", "Lake Biwa", "NZ Volcanic"),
  xmin = c(6.40, 135.75, 175.60), xmax = c(9.30, 136.45, 176.75),
  ymin = c(45.75, 34.95, -38.95), ymax = c(47.35, 35.55, -37.90),
  cx   = c(7.85, 136.10, 176.18), cy   = c(46.55, 35.25, -38.42)
)

# Read exact returned WGS84 extents from arcpy metadata (zero local drive paths)
gis_meta <- jsonlite::fromJSON("v12_gis_wgs84/wgs84_metadata.json")
bb_world <- as.numeric(gis_meta$rasters$world_shaded_relief_wgs84$bbox)
bb_swiss <- as.numeric(gis_meta$rasters$sat_swiss_alpine_wgs84$bbox)
bb_biwa  <- as.numeric(gis_meta$rasters$sat_biwa_japan_wgs84$bbox)
bb_nz    <- as.numeric(gis_meta$rasters$sat_nz_rotorua_taupo_wgs84$bbox)

pa <- ggplot() +
  make_raster_layer("v12_gis_wgs84/world_shaded_relief_wgs84.png", bb_world) +
  geom_polygon(data = world_poly, aes(long, lat, group = group), fill = NA, colour = "#8C9AA1", linewidth = 0.16, alpha = 0.55) +
  geom_point(data = df_722, aes(X, Y, fill = c17_0), shape = 21, colour = "white", stroke = 0.16, size = 1.65, alpha = 0.88) +
  geom_point(data = df_22, aes(X, Y), shape = 24, fill = PAL_GOLD, colour = PAL_INK, stroke = 0.45, size = 2.4) +
  geom_point(data = df_16, aes(X, Y), shape = 23, fill = PAL_RED, colour = "white", stroke = 0.45, size = 2.4) +
  geom_point(data = zoom_boxes, aes(cx, cy), shape = 21, fill = NA, colour = PAL_RED, stroke = 1.15, size = 5.5) +
  scale_fill_gradientn(
    colours = PAL_DIV5, trans = "sqrt", breaks = c(0, 10, 35, 80),
    name = "Baseline C17 (days/yr)",
    guide = guide_colourbar(barwidth = 11, barheight = 0.55, title.position = "left", title.vjust = 0.85)
  ) +
  scale_x_continuous(breaks = seq(-180, 180, 60), labels = c("180°","120°W","60°W","0°","60°E","120°E","180°"), expand = c(0, 0)) +
  scale_y_continuous(breaks = seq(-60, 60, 30), labels = c("60°S","30°S","0°","30°N","60°N"), expand = c(0, 0)) +
  coord_fixed(ratio = 1.0, xlim = c(-180, 180), ylim = c(-64, 76), expand = FALSE) +
  labs(
    tag = "a",
    title = "Global WGS84 lake network (EPSG:4326 via ArcPy) and regional study basins",
    subtitle = "Circles: 722 oxythermal basins (to 60.69°S)  |  Gold triangles: 22 PDE calibration lakes  |  Crimson diamonds: 16 held-out blind lakes  |  Rings: insets (b–d)",
    x = NULL, y = NULL
  ) +
  theme(
    panel.border = element_rect(colour = "#6A7A82", fill = NA, linewidth = 0.5),
    axis.line = element_blank(),
    panel.grid.major = element_line(colour = alpha("#4B5D67", 0.22), linewidth = 0.25, linetype = "dotted"),
    legend.position = "bottom"
  )

# Local real true-color satellite zoom insets (WGS84 EPSG:4326 using exact returned Esri extents)
sat_inset <- function(png_path, bbox, xlim_v, ylim_v, pts_df, lbl_col, tag, title, sub, pt_col = PAL_GOLD) {
  ggplot() +
    make_raster_layer(png_path, bbox) +
    geom_point(data = pts_df, aes(X, Y), shape = 21, fill = pt_col, colour = "white", stroke = 0.7, size = 2.7) +
    geom_label_repel(
      data = pts_df, aes(X, Y, label = .data[[lbl_col]]),
      size = 2.45, fontface = "bold", colour = PAL_INK, fill = alpha("white", 0.88),
      label.padding = unit(0.14, "lines"), label.size = 0.22,
      min.segment.length = 0, segment.colour = "white", segment.size = 0.45,
      box.padding = 0.28, seed = 42
    ) +
    scale_x_continuous(breaks = pretty(xlim_v, n = 3), labels = function(x) sprintf("%.1f°E", x), expand = c(0, 0)) +
    scale_y_continuous(breaks = pretty(ylim_v, n = 3), labels = function(y) ifelse(y >= 0, sprintf("%.1f°N", y), sprintf("%.1f°S", abs(y))), expand = c(0, 0)) +
    coord_fixed(ratio = 1 / cos(mean(ylim_v) * pi / 180), xlim = xlim_v, ylim = ylim_v, expand = FALSE) +
    labs(tag = tag, title = title, subtitle = sub, x = NULL, y = NULL) +
    theme(
      panel.border = element_rect(colour = PAL_INK, fill = NA, linewidth = 0.55),
      axis.line = element_blank(), panel.grid = element_blank(),
      axis.text = element_text(size = 7.2),
      plot.title = element_text(size = 9.0), plot.subtitle = element_text(size = 7.3)
    )
}

swiss_pts <- df_22 |> filter(grepl("^CH_", lake_id)) |> mutate(lbl = sub("^Lake ", "", sub("\\.South$", " S.", name)))
pb <- sat_inset("v12_gis_wgs84/sat_swiss_alpine_wgs84.png", bb_swiss, c(6.40, 9.30), c(45.75, 47.35),
                swiss_pts, "lbl", "b", "Swiss Alpine deep lakes", "True-color satellite (WGS84) · 4 ice-free basins", PAL_GOLD)

biwa_pts <- data.frame(X = 136.12, Y = 35.31, lbl = "Biwa North Basin")
pc <- sat_inset("v12_gis_wgs84/sat_biwa_japan_wgs84.png", bb_biwa, c(135.75, 136.45), c(34.95, 35.55),
                biwa_pts, "lbl", "c", "Lake Biwa North Basin", "True-color (WGS84) · 10 yr (2005–2022)", PAL_PEACH)

nz_sub <- df_nz |> filter(lake %in% c("Lake Taupo", "Lake Rotoiti", "Lake Rotoma", "Lake Tarawera", "Lake Okataina", "Lake Okaro")) |>
  mutate(lbl = sub("^Lake ", "", lake))
pd <- sat_inset("v12_gis_wgs84/sat_nz_rotorua_taupo_wgs84.png", bb_nz, c(175.60, 176.75), c(-38.95, -37.90),
                nz_sub, "lbl", "d", "NZ volcanic caldera lakes",
                sprintf("WGS84 geodesic: %.2f km (Rotoiti–Rotoma)", gis_meta$rotoiti_rotoma_geodesic_km), PAL_RED)

# Panel e: Dense 365-day isolated 2019 trajectory with exact 2019 plotted-year contrasts computed dynamically!
q365 <- v12("simstrat_daily_365d_quantiles") |>
  mutate(window = factor(window, levels = c("Overturn", "OpenMix", "August", "Onset"),
                         labels = c("Winter Overturn", "Pre-Onset (OpenMix)", "Mid-Summer August", "Spring Onset")))
win_cols_lbl <- c("Winter Overturn" = PAL_RED, "Pre-Onset (OpenMix)" = PAL_GOLD, "Mid-Summer August" = PAL_SKY, "Spring Onset" = PAL_BLUE)

iso19 <- v12("simstrat_22lakes_isolated_pulses") |> filter(protocol == "A_isolated", target_year == 2019)
p19 <- function(col) {
  w <- iso19 |> select(lake_id, window, val = all_of(col)) |> pivot_wider(names_from = window, values_from = val)
  d <- w$Overturn - w$Onset
  list(m = mean(d), p = wilcox.test(d, exact = TRUE)$p.value)
}
s30 <- p19("d_qh_30"); s90 <- p19("d_qh_90"); s180 <- p19("d_qh_180"); s365 <- p19("d_qh_365")

pe <- ggplot(q365, aes(lag_day, colour = window, fill = window)) +
  geom_hline(yintercept = 0, colour = PAL_INK, linetype = "dashed", linewidth = 0.45) +
  geom_ribbon(aes(ymin = q10, ymax = q90), alpha = 0.14, colour = NA) +
  geom_ribbon(aes(ymin = q25, ymax = q75), alpha = 0.28, colour = NA) +
  geom_line(aes(y = mean), linewidth = 0.85) +
  scale_colour_manual(values = win_cols_lbl, name = "2019 isolated +4 °C × 14 d") +
  scale_fill_manual(values = win_cols_lbl, name = "2019 isolated +4 °C × 14 d") +
  scale_x_continuous(breaks = c(0, 30, 90, 180, 270, 365), expand = c(0.01, 0.01)) +
  labs(
    tag = "e",
    title = "365-day isolated-pulse deep heat trajectories (2019, 22 lakes)",
    subtitle = sprintf("Solid: 22-lake mean | Bands: 25–75%% & 10–90%% quantiles | Plotted 2019 Overturn − Onset:\n+%.2f (30 d, P = %.2e), +%.2f (90 d), +%.2f (180 d), +%.2f MJ/m² (365 d, P = %.2f)",
                       s30$m, s30$p, s90$m, s180$m, s365$m, s365$p),
    x = "Days after 2019 pulse end",
    y = "Deep heat anomaly below thermocline (MJ/m²)"
  ) +
  guides(colour = guide_legend(nrow = 2), fill = guide_legend(nrow = 2))

# Panels f & g: 600-DPI 3D Thermal-Diode Surface Heatmaps
pf <- ggdraw() + draw_grob(raster_grob_from_png("figures/panels_3d/v12_3d_overturn_surface.png")) +
  labs(tag = "f") + theme(plot.tag = element_text(size = 12.5, face = "bold", colour = PAL_INK))
pg <- ggdraw() + draw_grob(raster_grob_from_png("figures/panels_3d/v12_3d_onset_surface.png")) +
  labs(tag = "g") + theme(plot.tag = element_text(size = 12.5, face = "bold", colour = PAL_INK))

row1 <- pa
row2 <- pb | pc | pd
row3 <- (pe | pf | pg) + plot_layout(widths = c(1.18, 1.0, 1.0))

fig1 <- (row1 / row2 / row3) + plot_layout(heights = c(1.42, 0.92, 1.15))
save_ng_fig(fig1, 1, width = 12.8, height = 11.4)
