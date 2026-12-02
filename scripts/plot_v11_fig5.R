source("scripts/v11_plot_common.R")
m <- v11("global_map")
world <- map_data("world")
a <- ggplot()+geom_polygon(data=world,aes(long,lat,group=group),fill="#E2E7E6",colour=NA)+
 geom_point(data=m,aes(lon,lat,colour=c17_0),alpha=.78,size=1.0)+coord_quickmap(xlim=c(-175,180),ylim=c(-64,76),expand=FALSE)+
 scale_colour_viridis_c(option="C",trans="sqrt",breaks=c(0,10,40,90),name="Baseline C17 (days/yr)",guide=guide_colourbar(barwidth=6,title.position="top"))+
 labs(tag="a",title="Baseline oxythermal refuge loss",subtitle=sprintf("Factorial C17  /  equal-lake mean %.2f days/yr",mean(m$c17_0)),x=NULL,y=NULL)+theme(legend.title=element_text(size=8),axis.text=element_blank(),panel.grid=element_blank())
regs <- m |> group_by(macro_v5) |> summarise(mean=mean(dc17_tp_targeted_only),n=n(),.groups="drop") |>
 mutate(region=recode(macro_v5,Asia_HighMtn_Pacific="Asia",Boreal_Europe="Boreal Europe",NA_East_Midwest_Canada="Eastern NA",NA_West_Mountain="Western NA",Southern_Hemisphere_Temperate="Southern temperate",Temperate_Alpine_Europe="Temperate Europe"))
b <- ggplot(regs,aes(mean,reorder(paste0(region," (",n,")"),mean)))+geom_col(fill=inks[1],width=.62)+
 labs(tag="b",title="Targeted phosphorus scenario",subtitle="Regional equal-lake means  /  untreated basins contribute zero",x="Change in C17 (days/yr)",y=NULL)
cm <- v11("cmip6")
curve <- function(k,tag,title,yaxis){
 cs <- cm |> mutate(u=.data[[paste0(k,"_u_m")]]-.data[[paste0(k,"_reference")]],
              full=.data[[paste0(k,"_52_m")]]-.data[[paste0(k,"_reference")]],
              partial=.data[[paste0(k,"_60")]]-.data[[paste0(k,"_reference")]],
              sd=.data[[paste0(k,"_u_sd")]],scenario=recode(ssp,ssp245="SSP2-4.5",ssp585="SSP5-8.5"))
 ggplot(cs,aes(year_mid,u))+geom_hline(yintercept=0,colour="grey50",linetype=2)+
 geom_ribbon(aes(ymin=u-sd,ymax=u+sd),fill="#DBDCDC")+
 geom_ribbon(aes(ymin=full,ymax=partial),fill=inks[1],alpha=.22)+
 geom_line(linewidth=.8,colour="#353F42")+geom_line(aes(y=full),linewidth=.65,colour=inks[1])+
 geom_line(aes(y=partial),linewidth=.6,colour=inks[1],linetype=3)+facet_wrap(~scenario)+
 scale_x_continuous(breaks=c(2025,2055,2095))+
 labs(tag=tag,title=title,subtitle="Grey: \u00b11 SD of absolute unmanaged levels; 2025 mean reference\nTeal: 60% linear scaling to 100% prescribed benefit",x="Decadal midpoint",y=yaxis)
}
c <- curve("c17","c","Duration of refuge loss","Change from 2025 C17 (days/yr)")
d <- curve("avd","d","Hypolimnetic redox-anoxia exposure","Change from 2025 (% vol d/yr)")
draw((a|b)/(c|d),5)
