suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(patchwork)
  library(cowplot)
  library(ggrepel)
  library(scales)
  library(terra)
  library(grid)
})

# Exact Nature Geoscience / user-specified 6-color palette (Reference Image 1)
PAL_SKY   <- "#83B9D9"  # RGB(131,185,217)
PAL_BLUE  <- "#195D94"  # RGB(25,93,148)
PAL_PEACH <- "#F6B596"  # RGB(246,181,150)
PAL_RED   <- "#B22233"  # RGB(178,34,51)
PAL_GOLD  <- "#F0BB5B"  # RGB(240,187,91)
PAL_SAND  <- "#E8E1D8"  # RGB(232,225,216)
PAL_INK   <- "#1C2B33"
PAL_MUTED <- "#4B5D67"

PAL_6     <- c(PAL_SKY, PAL_BLUE, PAL_PEACH, PAL_RED, PAL_GOLD, PAL_SAND)
PAL_DIV5  <- c(PAL_BLUE, PAL_SKY, "#F7F5F2", PAL_PEACH, PAL_RED)
PAL_DIV7  <- c("#12426B", PAL_BLUE, PAL_SKY, "#F7F5F2", PAL_PEACH, "#D9605A", PAL_RED)

WIN_COLS  <- c(
  Overturn = PAL_RED,
  OpenMix  = PAL_GOLD,
  August   = PAL_SKY,
  Onset    = PAL_BLUE
)

read_data <- function(name) read.csv(file.path("data", paste0(name, ".csv")), check.names = FALSE, stringsAsFactors = FALSE)
v11 <- function(name) read_data(paste0("v11_", name))
v12 <- function(name) read_data(paste0("v12_", name))

theme_ng <- function(base_size = 9.5) {
  theme_classic(base_size = base_size, base_family = "Segoe UI") +
    theme(
      plot.background   = element_rect(fill = "white", colour = NA),
      panel.background  = element_rect(fill = "white", colour = NA),
      axis.line         = element_line(colour = PAL_INK, linewidth = 0.45),
      axis.ticks        = element_line(colour = PAL_INK, linewidth = 0.40),
      axis.ticks.length = unit(3.2, "pt"),
      axis.title        = element_text(size = base_size, face = "bold", colour = PAL_INK),
      axis.text         = element_text(size = base_size - 1.0, colour = "#2C3E47"),
      panel.grid.major.y = element_line(colour = "#EDF0F2", linewidth = 0.32),
      panel.grid.major.x = element_blank(),
      panel.grid.minor  = element_blank(),
      plot.title        = element_text(size = base_size + 0.6, face = "bold", colour = PAL_INK, margin = margin(b = 2), lineheight = 1.12),
      plot.subtitle     = element_text(size = base_size - 1.5, colour = PAL_MUTED, margin = margin(b = 5), lineheight = 1.15),
      plot.tag          = element_text(size = base_size + 3.0, face = "bold", colour = PAL_INK),
      strip.background  = element_rect(fill = "#F4F1EC", colour = NA),
      strip.text        = element_text(size = base_size - 0.8, face = "bold", colour = PAL_INK),
      legend.position   = "bottom",
      legend.background = element_rect(fill = "white", colour = NA),
      legend.key        = element_rect(fill = "white", colour = NA),
      legend.title      = element_text(size = base_size - 1.0, face = "bold", colour = PAL_INK),
      legend.text       = element_text(size = base_size - 1.2, colour = PAL_INK),
      legend.margin     = margin(t = 2, b = 1),
      plot.margin       = margin(6, 12, 6, 8)
    )
}

theme_set(theme_ng())

raster_grob_from_png <- function(path) {
  r <- terra::rast(path)
  arr <- terra::as.array(r)
  if (length(dim(arr)) == 3 && dim(arr)[3] >= 3) arr <- arr[, , 1:3, drop = FALSE]
  if (max(arr, na.rm = TRUE) > 1) arr <- arr / 255
  arr[is.na(arr)] <- 1
  arr[arr < 0] <- 0
  arr[arr > 1] <- 1
  grid::rasterGrob(arr, interpolate = TRUE, width = unit(1, "npc"), height = unit(1, "npc"))
}

save_ng_fig <- function(plot_obj, fig_num, width = 11.4, height = 8.4) {
  dir.create("figures", showWarnings = FALSE)
  pdf_fn <- file.path("figures", sprintf("fig%d_v12.pdf", fig_num))
  png_fn <- file.path("figures", sprintf("fig%d_v12.png", fig_num))
  ms_pdf <- file.path("figures", sprintf("fig%d_ms.pdf", fig_num))
  ggsave(pdf_fn, plot_obj, device = cairo_pdf, family = "Segoe UI", width = width, height = height, bg = "white")
  ggsave(png_fn, plot_obj, width = width, height = height, dpi = 350, bg = "white")
  file.copy(pdf_fn, ms_pdf, overwrite = TRUE)
  cat(sprintf("[FIG OK] %s, %s & %s\n", pdf_fn, png_fn, ms_pdf))
}
