source("scripts/v11_plot_common.R")
s <- v11("s2_optics") |> mutate(lbl=factor(kd_min,c(0,.60,.85),c("All","Kd >=0.60","Kd >=0.85")))
a <- ggplot(s,aes(lbl,auc,colour=model,group=model))+geom_hline(yintercept=.5,linetype=2,colour="grey60")+
 geom_line(linewidth=.65)+geom_point(size=2.4)+scale_colour_manual(values=inks)+
 labs(tag="a",title="Optical classification of chemistry extremes",subtitle="Extreme colour:chlorophyll tails within each Kd subset\nDarkest subset: Kd \u2265 0.85 m^-1",x="Field attenuation subset",y="Out-of-fold ROC AUC")
h <- v11("nla_hurdle_clean")
b <- ggplot(h,aes(regime,positive/n_lakes,fill=regime))+geom_col(width=.52)+
 geom_text(aes(label=sprintf("%d / %d",positive,n_lakes)),vjust=-.5,size=3.4)+
 scale_fill_manual(values=c(inks[2],inks[1]),guide="none")+scale_y_continuous(labels=scales::label_percent(),limits=c(0,.42))+
 labs(tag="b",title="Oxygenated cold refuge in dark lakes",subtitle="Kd \u2265 0.85 m^-1 \u00b7 extreme classes\nSix class-switching lakes excluded",x=NULL,y="Lakes with positive mean H17")
o <- v11("nla_ols_clean") |> mutate(lbl=recode(target,H17="H17 (m)",H20="H20 (m)",t_bot="Bottom T (\u00b0C)",o_bot="Bottom DO (mg/L)",z_th="Thermocline (m)",bottom_anoxia="Anoxia (probability)"),drv=ifelse(driver=="ln_chla","ln chlorophyll","ln colour"))
c <- ggplot(o,aes(beta,lbl,colour=drv))+geom_vline(xintercept=0,linetype=2)+
 geom_pointrange(aes(xmin=lo,xmax=hi),orientation="y",position=position_dodge(.45))+
 scale_colour_manual(values=inks[1:2])+labs(tag="c",title="Laboratory optical gradients",subtitle="95% CIs clustered by geo_key  /  visits: 847 (depth), 910 (others)",x="Change per unit of ln predictor",y=NULL)
v <- (v11("v5_benchmarks") |> filter(archive=="benchmarks")) |> filter(grepl("LCO",label)) |>
 mutate(test=ifelse(grepl("-> Europe",label),"NA  to  EU","EU  to  NA"),model=ifelse(grepl("M2b",label),"M2b","M2a"))
n <- (v11("v5_benchmarks") |> filter(archive=="external")) |> slice(c(1,5)) |> mutate(test="External NLA",model=c("M2a","M2b"))
bench <- bind_rows(v,n) |> select(test,model,T17_O3_f1,T17_O3_prr) |> pivot_longer(starts_with("T17"),names_to="metric",values_to="value") |> mutate(metric=ifelse(grepl("f1",metric),"Refuge collapse F1","False-safe rate"))
d <- ggplot(bench,aes(test,value,colour=model))+geom_point(position=position_dodge(.32),size=2.6)+facet_wrap(~metric)+
 scale_colour_manual(values=inks[1:2])+scale_y_continuous(limits=c(0,100))+theme(axis.text.x=element_text(angle=25,hjust=1))+
 labs(tag="d",title="Transportability of V5 predictions",subtitle="V5: M2a OLI / M2b adds Sentinel-2\nPanel a fusion: S2 + OLI, omitting opt_log_rnir\nChemistry errors: 16/51 FPR (31.4%), 16/48 FDR (33.3%)",x=NULL,y="Percent")
draw((a|b)/(c|d),4)

