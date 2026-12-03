# OxyStrata

**Stratified-Lake Oxythermal & Optical Framework**

**OxyStrata** is a fully reproducible physical–biogeochemical modeling, geospatial (ArcGIS `arcpy` WGS84), and multi-continent observational audit framework investigating how **seasonal heat-transfer gates across the thermocline** and **optical–oxygen elasticity (light-attenuation cooling vs. sediment oxygen demand)** govern cold-water oxythermal refugia ($H_{17}$, $C_{17}$) in stratified lakes.

> **Repository scope:** This public repository contains the complete, self-contained **OxyStrata (V12.2)** numerical modeling pipeline, staged meteorological/observational datasets, WGS84 GIS layers & real satellite basemaps (`v12_gis_wgs84/`), unclipped 600-DPI 3D surface panels & Origin matrix CSVs (`figures/panels_3d/`, `figures/origin_matrices/`), statistical audit scripts, one-command reproduction runner (`reproduce.py`), and all six publication figures (`figures/fig1_v12.{pdf,png}` – `fig6_v12.{pdf,png}`). Unpublished manuscript prose and double-blind LaTeX sources (`tex/`, `Manuscript_*.pdf`) are excluded prior to publication.

---

## Key Scientific Components & Verified V12.2 Benchmarks

1. **Simstrat v3.05 + AED2 Seasonal Heat-Transfer Gates, Independent Enthalpy Balance & Achieved Breakup Audit (22 Lakes)**
   - **Recurring fixed forcing ($+4\,^\circ\mathrm{C} \times 14\,\mathrm{d} = 56\,^\circ\mathrm{C\cdot d}$):** Winter `Overturn` retains more deep heat below the baseline thermocline than spring `Onset` in **22/22** lakes at +7, +30, and +90 days (exact two-sided Wilcoxon $P = 4.768 \times 10^{-7}$; day-30 mean **$+6.87\ \mathrm{MJ\,m^{-2}}$**).
   - **Isolated single-year pulses (zero prior-year carryover, 2017/2019/2021):** Three-year lake-mean `Overturn − Onset` remains **22/22 positive** (**61/66** individual lake-years at +30 d, **54/66** at +90 d): **$+5.44\ \mathrm{MJ\,m^{-2}}$** (+30 d, $P = 4.77 \times 10^{-7}$), **$+4.78\ \mathrm{MJ\,m^{-2}}$** (+90 d, $P = 4.77 \times 10^{-7}$), **$+3.82\ \mathrm{MJ\,m^{-2}}$** (+180 d, $P = 1.57 \times 10^{-5}$), decaying to $+0.91\ \mathrm{MJ\,m^{-2}}$ at +365 d ($P = 0.166$).
   - **Independent enthalpy-vs-flux closure (native `HA/HW/HK/HV/Rad0`):** Across 10 open/thin-ice basins, 14-day integrated surface flux ($+39.23\ \mathrm{MJ\,m^{-2}}$) closes independently computed water enthalpy ($+37.29\ \mathrm{MJ\,m^{-2}}$) to a median $|\text{residual}| = 1.54\ \mathrm{MJ\,m^{-2}}$ (overall median $|{\rm water\ residual}| = 1.19\ \mathrm{MJ\,m^{-2}}$). Across 12 frozen weak responders (median $135.4$ ice-d/yr, $0.479\ \mathrm{m}$ ice, $100\%$ of window days $>1\ \mathrm{cm}$), winter pulses divert $+18.43\ \mathrm{MJ\,m^{-2}}$ into ice latent melt while water enthalpy shifts by only $+0.26\ \mathrm{MJ\,m^{-2}}$.
   - **Pre-onset (`OpenMix`) vs. achieved strictly ice-free breakup audit:** Under 2019 isolated $+25.0 \pm 0.25\ \mathrm{MJ\,m^{-2}}$ matched storage, shifting from `Overturn` to `OpenMix` increases single-window attainment from 9 to 18 lakes and paired coverage from 9 to **17 pairs** ($+5.79\ \mathrm{MJ\,m^{-2}}$, $P = 1.53 \times 10^{-4}$; cumulative anoxia $-74.0\ \%\mathrm{vol\,d}$, median $0.0$, $9$ nonzero pairs, $P = 0.301$), comprising 7 strictly ice-free pairs ($+8.34\ \mathrm{MJ\,m^{-2}}$) and 10 partial/full-ice melt-transition pairs ($+4.00\ \mathrm{MJ\,m^{-2}}$). Enforcing strictly zero ice between actual lake-year ice-off and actual stratification onset confirms strong retention where a 14-day ice-free gap exists (`13/66` lake-years across 7 lakes: **$+19.48\ \mathrm{MJ\,m^{-2}}$**, `7/7`, $P = 0.016$), while showing rapid spring stratification closes that gap in most frozen lake-years (7-day seasonal-ice subset `12` lake-years / 7 lakes: $+0.75\ \mathrm{MJ\,m^{-2}}$, $P = 1.000$).

2. **Independent Unconfounded GLM v3.05 Cross-Validation (Baseline-Held Precipitation Phase & Physical Wet-Volume Integration)**
   - Holding baseline rain/snow amount and phase strictly identical between control and pulsed runs and integrating over actual wet column layers (396 archived rows, native ice in 14/22 lakes), GLM v3.05 independently reproduces fixed-forcing deep heat trapping at **+7 d** (`Overturn − Onset`: $+7.25\ \mathrm{MJ\,m^{-2}}$, `18/22`, $P = 0.0047$, $\rho = 0.657$; `OpenMix − Onset`: $+9.07\ \mathrm{MJ\,m^{-2}}$, `13/22`, $P = 0.011$, $\rho = 0.563$) and **+30 d** (`OpenMix − Onset`: **$+6.13\ \mathrm{MJ\,m^{-2}}$**, `13/22`, $P = 0.014$, $\rho = 0.456$; fixed baseline GLM thermocline **$+6.67\ \mathrm{MJ\,m^{-2}}$**, `14/22`, $P = 0.0083$; deep basins $\ge 25\ \mathrm{m}$, $\rho = 0.533$).
   - **Honest model boundaries:** Under unconfounded 2019 matched 25 MJ storage, GLM yields a weaker non-significant contrast ($+1.48\ \mathrm{MJ\,m^{-2}}$, $5/14$, $P = 0.808$; 10 dual-matched lakes: Simstrat $+7.36$ vs. GLM $+2.22\ \mathrm{MJ\,m^{-2}}$, $P = 0.375$), and the 2019 `benthic_mode = 1` conduction sensitivity shows no systematic reduction (own-boundary paired $P = 0.924$; reference-boundary paired $P = 0.610$).

3. **Optical–Oxygen Elasticity ($\gamma_i^*$), Realized SOD Decomposition & 16-Lake Cross-Hemisphere Blind Benchmark**
   - **Realized vs. prescribed AED2 `OXY_sed_oxy` (`+50% Kd`, 22 lakes):** Median deviations from $1.5^\gamma$ across $\gamma = 0, 0.25, 0.50, 0.85, 1.38$ are $+2.4\%, +1.0\%, -0.04\%, -2.4\%, -6.0\%$ ($\gamma = 1.38$ median $1.645$ vs. $1.750$, range $1.222\text{--}1.786$; minor cooling feedback $-0.2\%$ alongside deepest-cell hypoxia damping while shallower sediment strata remain oxygenated).
   - **16 held-out lakes (8 New Zealand SH + 8 US NH; frozen before simulation, SHA-256 verified):** Pooled $\rho = 0.662$ masks NZ $\rho = 0.929$ vs. US $\rho = 0.333$; absolute transfer fails ($\log\text{-}R^2 = -0.805$, 67/80 signs vs. 72/80 for depth alone, paired sign-flip $P = 0.307$; three US basins `U08`/`U06`/`U07` account for 66.2% of squared log error).

4. **Multi-Continent Observational Archives, Exploratory 3-Cycle NLA Longitudinal Panel & Conditional CMIP6 Scenarios**
   - **US EPA NLA Cross-Sectional ($N = 708$ lakes, 910 summer $\ge 8\ \mathrm{m}$ visits) & Exploratory 3-Cycle Longitudinal Panel (`2012, 2017, 2022`; 200 repeat-cycle lakes, 450 visits; `z_th` 175 lakes / 387 visits):** Extreme humic-dark lakes retain $H_{17} > 0$ 3.5× more often than algal-dark lakes ($26/80$ vs. $7/76$, Fisher $P = 3.76 \times 10^{-4}$). Within-lake two-way Lake + Cycle FE (`cluster-t` inference) retains negative chlorophyll refuge/DO point slopes and humic cooling/shoaling point slopes, while all 12 focal CIs span zero (6 Chl-vs-Color difference tests $P = 0.310\text{--}0.985$).
   - **Oceania, Asia, Europe & North America:** New Zealand LERNZdb (931 releases → 904 distinct / 902 assigned casts; Rotoiti–Rotoma `arcpy` WGS84 geodesic $= 15.0010\ \mathrm{km}$, 9-lake $\ln K_d$–DO $r = -0.869$), Lake Biwa KU1 (Figshare DOI `10.6084/m9.figshare.35024812.v2`, 58 casts across 10 sampled years 2005–2022, deep-T $P = 1.31 \times 10^{-4}$; 8 annual DO minima $\rho = -0.810, P = 0.0218$), Lake Mashu (77 JJA days), Northern L1 profiles, US 5-state summerkills (`IA, DE, GA, MN, WI`; $N = 201$), Sweden SLU fisheries (345 lakes / 126-lake CV), and 722-lake CMIP6 conditional scenarios (317 targeted basins; 2095 AVD cuts $29.6\text{--}49.3\%$ SSP2-4.5, $28.0\text{--}46.7\%$ SSP5-8.5).

---

## Publication Figures (V12.2 — R + ArcPy WGS84 + 600-DPI Unclipped 3D Surfaces)

| Figure | Description | Preview |
|---|---|---|
| **Fig. 1** | ArcPy WGS84 global lake network, 3 exact-extent true-color satellite insets, 2019 365-day nested-quantile trajectories, and unclipped 3D depth–time carpets | [fig1_v12.png](figures/fig1_v12.png) · [PDF](figures/fig1_v12.pdf) |
| **Fig. 2** | Ward-clustered 22-lake thermal-diode matrix, isolated fixed & 25 MJ matched violin-boxplots, unconfounded Simstrat vs. GLM marginal-density scatter, and native winter surface heat-flux bars | [fig2_v12.png](figures/fig2_v12.png) · [PDF](figures/fig2_v12.pdf) |
| **Fig. 3** | 3D optical–oxygen trade-off surface, realized vs. prescribed AED2 benthic flux, 16-lake blind marginal-density scatter, and model error / within-dose AUC diagnostics | [fig3_v12.png](figures/fig3_v12.png) · [PDF](figures/fig3_v12.pdf) |
| **Fig. 4** | Paired NZ 1-m profiles (81 casts), Lake Biwa & NZ 9-lake scatter plots, cross-continental fixed-effects odds ratios, and Swedish gillnet slopes / 100-split CV distributions | [fig4_v12.png](figures/fig4_v12.png) · [PDF](figures/fig4_v12.pdf) |
| **Fig. 5** | 910-visit / 708-lake EPA NLA 2D optical space, extreme humic vs. algal dark-lake violins, cross-sectional vs. 10-yr 3-cycle within-lake FE forest plot, and Sentinel-2 / neural transfer limits | [fig5_v12.png](figures/fig5_v12.png) · [PDF](figures/fig5_v12.pdf) |
| **Fig. 6** | 722-lake dual-axis regional targeting counts & relief, sqrt-scaled boxplots with true arithmetic means, and piecewise-linear CMIP6 SSP2-4.5 / SSP5-8.5 nested-ribbon trajectories | [fig6_v12.png](figures/fig6_v12.png) · [PDF](figures/fig6_v12.pdf) |

---

## Quickstart Reproduction

```bash
pip install -r requirements.txt
python reproduce.py
```

- **Default mode (`python reproduce.py`)**: Verifies SHA-256 checksums, replays all field archives and the 3-cycle NLA longitudinal panel, renders unclipped 600-DPI 3D panels + Origin matrix CSVs, regenerates `V12_Execution_Summary.md`, and renders all six publication figures (`figures/fig1_v12.{pdf,png}` – `fig6_v12.{pdf,png}`).
- **Full physical re-integration (`python reproduce.py --full-pde`)**: Re-executes the full Simstrat v3.05 + AED2 suites (recurring, multi-dose $\gamma^*$, blind 16-lake, independent enthalpy closure & achieved strictly ice-free breakup), unconfounded GLM v3.05 (baseline-held precipitation phase & physical wet-volume integration), and 365-day trajectory exports.
- **R packages required for figures**: `ggplot2`, `dplyr`, `tidyr`, `patchwork`, `cowplot`, `ggrepel`, `scales`, `terra`, `jsonlite`.

---

## Integrity Checksums (SHA-256)

| Artifact | SHA-256 |
|---|---|
| `data/v11_gamma_star_unseen16_predictions_frozen.csv` | `ce54b9c7152438cc59f35e47c3c94afca87cdf2d23ad4fdb8f573d8ff4f43b90` |
| `v11_assets/simstrat_win_305.exe` (Eawag release `v3.05`, banner `3.04 + AED2`) | `03682a78bf1a6bfb31140b33f91b54e527a2ae01e1616ac2b4437f0c19d4f363` |

## License

- **OxyStrata code & analysis scripts:** MIT License (see [LICENSE](LICENSE)).
- **Simstrat & GLM executables:** GNU General Public License v3.0 (Eawag Applied System Analysis / UWA Aquatic Ecodynamics; see `v11_assets/GPL-3.0.txt`).
- **Upstream observational archives:** Governed by their original public-domain / CC-BY terms (including Lake Biwa CTD CC BY 4.0, DOI `10.6084/m9.figshare.35024812.v2`).
