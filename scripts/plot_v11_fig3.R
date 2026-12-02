source("scripts/v11_plot_common.R")
l <- v11("l1_strata") |> filter(feature=="water_hw_surf") |>
 mutate(lbl=paste(c("H17 <1 m","H20 <1 m","Bottom DO <1 mg/L")[match(outcome,c("Obs_H17_Collapse","Obs_H20_Collapse","Obs_Bottom_Anoxia_1mg"))],sprintf("(%d strata)",n_strata)))
forest <- function(data,tag,title,sub){
 ggplot(data,aes(estimate,lbl,colour=group))+geom_vline(xintercept=1,linetype=2,colour="grey50")+
 geom_pointrange(aes(xmin=lo,xmax=hi),orientation="y",position=position_dodge(.45),linewidth=.44)+
 scale_colour_manual(values=inks)+scale_x_log10()+labs(tag=tag,title=title,subtitle=sub,x="Odds ratio (95% interval, log scale)",y=NULL)
}
a <- forest(transmute(l,lbl,estimate=or_val,lo=or_lo,hi=or_hi,group="Surface heatwave"),"a","Northern summer profiles","Within-lake and calendar-month comparisons")+guides(colour="none")
n <- v11("nz_fe_logit_clean") |> filter(analysis=="FE_logit") |> mutate(lbl=recode(predictor,z_days_since_winter="Days since winter",water_hw="Surface temp anomaly (>90th)",z_t2m_anom_7d="Air anomaly"),group=recode(outcome,anoxic="DO <1 mg/L",hypoxic="DO <3 mg/L"))
b <- forest(n,"b","New Zealand deep casts","Lake fixed effects  /  time and air per SD")
f <- v11("us_kills") |> filter(subset %in% c("PeakStrat_5States_Hygienic_JulSep","WI_Pathogen_Infectious_NegativeControl")) |>
 mutate(group=ifelse(grepl("Peak",subset),"Natural, Jul-Sep","Pathogen control"),lbl=sub("(+1 SD)","(per SD)",feature,fixed=TRUE),estimate=or_val,lo=or_lo,hi=or_hi)
c <- forest(f,"c","US fish-kill reports","Five-state summerkills  /  Wisconsin controls")
s <- v11("sweden_fe") |> filter(grepl("silent_anom_p[35]",feature)) |> mutate(label=ifelse(grepl("^mjja",feature),"May-Aug","Jun-Aug"),label=paste(label,ifelse(grepl("p3",feature),"3 yr","5 yr"))) |> distinct(label,.keep_all=TRUE)
cv <- v11("sweden_cv_clean") |> filter(endpoint=="lost_cold",scheme=="stratified",model=="depth_TP_TOC")
inset <- ggplot(cv,aes(gain_vs_depth))+geom_histogram(binwidth=.007,fill=inks[1],boundary=0)+geom_vline(xintercept=0,linetype=2)+labs(title="126 lakes \u00b7 100 splits",x="AUC gain",y=NULL)+theme(axis.text=element_text(size=6),axis.title=element_text(size=7),plot.title=element_text(size=7),plot.margin=margin(1,2,1,2),plot.background=element_rect(fill="white",colour=NA))
d <- ggplot(s,aes(beta,label))+geom_vline(xintercept=0,linetype=2)+geom_pointrange(aes(xmin=lo,xmax=hi),orientation="y",colour=inks[3])+scale_x_continuous(limits=c(-.31,.37))+
 labs(tag="d",title="Swedish cold-water catch rates",subtitle="345 lakes \u00b7 1,892 observations  /  prior summer temperature",x="Slope for log catch per unit effort",y=NULL)+inset_element(inset,left=.58,bottom=.13,right=1,top=.94,ignore_tag=TRUE)
draw((a|b)/(c|d),3)
