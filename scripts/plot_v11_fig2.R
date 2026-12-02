source("scripts/v11_plot_common.R")
train <- v11("gamma_star_22lakes_multidose")
roots <- distinct(train,lake_id,kd_fraction,gamma_star_h17) |> filter(is.finite(gamma_star_h17))
a <- ggplot(roots,aes(factor(kd_fraction),gamma_star_h17,group=lake_id))+
 geom_line(colour="#7A9899",alpha=.65)+geom_point(size=1.3,colour=inks[1])+
 labs(tag="a",title="Critical elasticity across optical doses",subtitle="Lines join identified roots for the same training lake",x="Fractional increase in light attenuation",y=expression(gamma^"*"))
u <- v11("gamma_star_unseen16_diagnostic") |> mutate(hemisphere=region)
labels <- u |> filter(grepl(":U0[68]_",lake_id)) |> mutate(label=sub(".*:(U[0-9]+)_.*","\\1",lake_id))
rho <- cor(u$pred_ols,u$gamma_star_h17,method="spearman")
logr <- 1-sum(u$log_residual^2)/sum((log(u$gamma_star_h17)-mean(log(u$gamma_star_h17)))^2)
stats <- sprintf("\u03c1 = %.3f  /  log-R\u00b2 = %.3f\nOLS %d/%d vs Depth %d/%d",rho,logr,sum(u$ols_correct),sum(u$n_signs),sum(u$depth_correct),sum(u$n_signs))
b <- ggplot(u,aes(pred_ols,gamma_star_h17,colour=hemisphere,shape=hemisphere))+
 geom_abline(slope=1,intercept=0,linetype=2,colour="grey50")+geom_point(size=2.6)+scale_colour_manual(values=inks[1:2])+
 geom_text(data=labels,aes(label=label),hjust=1.12,vjust=-.55,size=2.8,show.legend=FALSE)+
 scale_x_log10(limits=c(.052,5.5))+scale_y_log10()+labs(tag="b",title="Blind predictions from field measurements",subtitle=stats,x="Frozen OLS prediction",y="Simulated critical elasticity")
av <- train |> filter(as.logical(primary)) |> group_by(kd_fraction,gamma) |> summarise(mid=median(d_avd1),lo=quantile(d_avd1,.25),hi=quantile(d_avd1,.75),.groups="drop")
c <- ggplot(av,aes(gamma,mid,colour=factor(kd_fraction),group=kd_fraction))+
 geom_hline(yintercept=0,linewidth=.3)+geom_line()+geom_pointrange(aes(ymin=lo,ymax=hi),position=position_dodge(.045),linewidth=.3)+
 scale_colour_manual(values=inks[1:3],labels=c("+25% Kd","+50% Kd","+100% Kd"))+
 labs(tag="c",title="Anoxic volume-days under darkening",subtitle="Summer exposure below 1 mg/L  /  lake medians and IQRs",x="Sediment-demand elasticity",y="Change in anoxic volume-days (% vol d)")
nz <- v11("nz_lakes_summary_clean") |> filter(n_deep>0)
d <- ggplot(nz,aes(kd_par,do_late))+geom_point(size=2.6,colour=inks[1])+scale_x_log10()+
 labs(tag="d",title="Light attenuation and deep oxygen",subtitle="Nine New Zealand lakes  /  underwater PAR profiles",x="Median PAR attenuation (1/m, log scale)",y="Late-season bottom oxygen (mg/L)")
draw((a|b)/(c|d),2)

