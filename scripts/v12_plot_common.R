suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(cowplot)
})

staged <- function(name) {
  read.csv(file.path("data", paste0(name, ".csv")), encoding = "UTF-8", check.names = FALSE)
}
teal <- "#0B6E75"
rust <- "#C9562B"
indigo <- "#54478C"
navy <- "#2B4162"
slate <- "#7A868C"
ink <- "#20343B"
window_colours <- c(Overturn = navy, OpenMix = teal, Onset = rust, August = indigo)
theme_set(theme_minimal(base_family = "sans", base_size = 10) +
  theme(text = element_text(colour = ink), axis.text = element_text(size = 8.5, colour = ink),
        axis.title = element_text(size = 9.3), axis.title.x = element_text(margin = margin(t = 5)),
        axis.title.y = element_text(margin = margin(r = 5)),
        panel.grid.minor = element_blank(), panel.grid.major.x = element_blank(),
        panel.grid.major.y = element_line(colour = "#DFE6E5", linewidth = .28),
        panel.spacing = grid::unit(9, "pt"),
        strip.text = element_text(face = "bold", size = 8.6, colour = navy),
        strip.background = element_rect(fill = "#EFF4F3", colour = NA),
        legend.position = "bottom", legend.title = element_blank(), legend.text = element_text(size = 8.3),
        legend.key.width = grid::unit(13, "pt"), legend.key.height = grid::unit(10, "pt"),
        legend.margin = margin(2, 0, 0, 0), legend.box.spacing = grid::unit(2, "pt"),
        plot.margin = margin(3, 8, 6, 3)))
panel <- function(tag, title, subtitle, chart, header = .23) {
  heading <- ggdraw() +
    draw_label(tag, x = .004, y = .96, hjust = 0, vjust = 1, size = 14, fontface = "bold", colour = ink) +
    draw_label(title, x = .072, y = .94, hjust = 0, vjust = 1, size = 11.6, fontface = "bold", colour = ink) +
    draw_label(subtitle, x = .072, y = .57, hjust = 0, vjust = 1, size = 8.7, lineheight = 1.05, colour = "#415B61")
  plot_grid(heading, chart, ncol = 1, rel_heights = c(header, 1 - header))
}
pair <- function(left, right, widths = c(1, 1)) plot_grid(left, right, nrow = 1, rel_widths = widths)
plate <- function(top, bottom, id, height = 7, heights = c(1, 1)) {
  fig <- plot_grid(top, bottom, ncol = 1, rel_heights = heights)
  fig <- ggdraw(fig) + theme(plot.margin = margin(6, 6, 5, 6))
  stem <- file.path("figures", paste0("fig", id, "_v12"))
  ggsave(paste0(stem, ".pdf"), fig, device = cairo_pdf, width = 8.75, height = height, bg = "white")
  ggsave(paste0(stem, ".png"), fig, device = function(...) png(..., type = "cairo", units = "in", res = 300),
         width = 8.75, height = height, bg = "white", dpi = 300)
  status <- system2(Sys.getenv("LAKE_PYTHON", unset = "python"),
                    c("scripts/build_manuscripts.py", "--figure", shQuote(paste0(stem, ".pdf"))))
  stopifnot(status == 0)
  for (ext in c(".pdf", ".png")) {
    target <- file.path("figures", paste0("fig", id, "_ng", ext))
    if (paste0(stem, ext) != target) stopifnot(file.copy(paste0(stem, ext), target, overwrite = TRUE))
  }
}
iqr_by <- function(data) {
  summarise(data, mid = median(value), lo = quantile(value, .25), hi = quantile(value, .75), .groups = "drop")
}
zero_y <- function() geom_hline(yintercept = 0, colour = slate, linewidth = .35)
equality_line <- function() geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = slate, linewidth = .45)

# Figure annotations share the report's lake weighting, denominators and rounding.
report_values <- function() {
  lines <- readLines("tex/values_extended.tex", encoding = "UTF-8")[-1]
  keys <- sub(".*csname StudyExt([[:alnum:]]+).*", "\\1", lines)
  values <- sub(".*endcsname\\{(.*)\\}$", "\\1", lines)
  setNames(values, keys)
}
