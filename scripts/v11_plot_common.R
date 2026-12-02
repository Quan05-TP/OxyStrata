suppressPackageStartupMessages({
  library(ggplot2); library(dplyr); library(tidyr); library(patchwork)
})
read_table <- function(name) read.csv(file.path("data", paste0(name, ".csv")),check.names=FALSE)
v11 <- function(name) read_table(paste0("v11_", name))
inks <- c("#006D77","#C85C36","#574675","#848D91")
windows <- c(Overturn=inks[1], Onset=inks[2], August=inks[3])
theme_set(theme_minimal(base_size=10,base_family="sans") +
  theme(panel.grid.minor=element_blank(),panel.grid.major.x=element_blank(),
    panel.spacing.x=grid::unit(16,"pt"),panel.grid.major.y=element_line(colour="#E2E6E6",linewidth=.3),
    plot.title=element_text(face="bold",size=11,colour="#18333A"),
    plot.subtitle=element_text(size=8.2,colour="#384E53",margin=margin(b=5)),
    strip.text=element_text(face="bold",size=8),
    plot.tag=element_text(face="bold",size=13),
    legend.position="bottom",legend.title=element_blank(),legend.text=element_text(size=8),
    axis.title=element_text(size=9),axis.text=element_text(colour="#293D40"),
    plot.margin=margin(7,8,6,6)))
draw <- function(fig,id){
 for(ext in c("pdf","png")){
   fn=file.path("figures",paste0("fig",id,"_v11.",ext))
   if(ext=="pdf") ggsave(fn,fig,device=cairo_pdf,width=9.0,height=6.8,bg="white")
   else ggsave(fn,fig,width=9.0,height=6.8,dpi=300,bg="white")
 }
}

