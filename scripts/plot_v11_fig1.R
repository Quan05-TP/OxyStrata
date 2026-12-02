source("scripts/v11_plot_common.R")
raw <- v11("pde_22lakes_seasonal_diode") |> filter(window %in% names(windows))
eligible <- raw |> filter(protocol=="B",clock=="post") |> group_by(lake_id) |> summarise(ok=all(as.logical(matched_025))) |> filter(ok) |> pull(lake_id)
labels <- c("A"="Fixed forcing  /  n=22","B"=paste0("Matched storage  /  n=",length(eligible)))
d <- raw |> filter(protocol=="A" | lake_id %in% eligible,clock %in% c("lag7","lag30","lag90")) |>
 group_by(protocol,window,clock) |> summarise(median=median(qh),q25=quantile(qh,.25),q75=quantile(qh,.75),.groups="drop") |>
 mutate(lag=factor(clock,c("lag7","lag30","lag90"),c("7","30","90")),protocol=factor(protocol,c("A","B"),labels))
a <- ggplot(d,aes(lag,median,colour=window,group=window)) +
 geom_hline(yintercept=0,linewidth=.25)+geom_line(linewidth=.5,position=position_dodge(.28))+
 geom_pointrange(aes(ymin=q25,ymax=q75),position=position_dodge(.28),linewidth=.34)+
 facet_wrap(~protocol)+scale_colour_manual(values=windows)+
 labs(tag="a",title="Heat retained below the thermocline",subtitle="Retained water-column heat storage target: 25 \u00b1 0.25 MJ/m\u00b2\nFixed forcing: +4 \u00b0C \u00d7 14 d; points show medians and IQRs",x="Days after pulse end",y="Deep heat anomaly (MJ/m2)")
prof <- v11("pde_22lakes_seasonal_profiles") |> filter(clock=="lag30",window %in% names(windows),protocol=="A" | lake_id %in% eligible) |>
 group_by(protocol,window,z_norm) |> summarise(dT=mean(dT),.groups="drop") |>
 mutate(protocol=factor(protocol,c("A","B"),labels))
b <- ggplot(prof,aes(dT,z_norm,colour=window))+geom_vline(xintercept=0,linewidth=.28)+geom_path(linewidth=.85)+
 scale_y_reverse()+scale_x_continuous(breaks=c(-.2,0,.3,.6))+facet_wrap(~protocol)+scale_colour_manual(values=windows)+labs(tag="b",title="Vertical heat redistribution",subtitle="7 three-window lakes; 8 winter\u2013onset pairs\nLugano South misses the August tolerance",x="Mean temperature anomaly (deg C)",y="Fraction of lake depth")
bwa <- v11("biwa_annual")
c <- ggplot(bwa,aes(jfm,ob))+geom_smooth(method="lm",formula=y~x,se=FALSE,linewidth=.6,colour=inks[1])+geom_point(size=2.3,colour=inks[1])+
 labs(tag="c",title="Winter air and deep oxygen at Biwa KU1",subtitle="July\u2013November sampled minimum in each year",x="Jan-Mar mean air temperature (deg C)",y="Deep dissolved oxygen (mg/L)")
nz <- v11("nz_profiles_clean")
d <- ggplot(nz,aes(do_med,z_bin,colour=season,fill=season))+
 geom_ribbon(aes(xmin=do_q25,xmax=do_q75),orientation="y",alpha=.16,colour=NA)+geom_path(linewidth=.75)+scale_y_reverse()+
 facet_wrap(~lake)+scale_x_continuous(breaks=c(0,4,8))+scale_colour_manual(values=inks[1:2])+scale_fill_manual(values=inks[1:2])+
 labs(tag="d",title="Oxygen profiles in two volcanic lakes",subtitle="Median lake coordinates 15.0 km apart  /  median and interquartile range",x="Dissolved oxygen (mg/L)",y="Cast depth (m)")
draw((a|b)/(c|d),1)



