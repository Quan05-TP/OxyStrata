# OxyStrata

**Stratified-Lake Oxythermal & Optical Framework**

**OxyStrata** is a fully reproducible physical–biogeochemical modeling and cross-hemisphere observational audit framework investigating how **seasonal heat transmission across the thermocline ("seasonal thermal diode")** and **optical–oxygen trade-offs (light-attenuation cooling vs. sediment oxygen demand)** govern cold-water oxythermal refuge ($H_{17}$, $C_{17}$) in stratified lakes.

> **Repository scope:** This public repository contains the complete, self-contained **OxyStrata (V12.1)** numerical modeling pipeline, staged meteorological/observational datasets, statistical audit scripts, one-command reproduction runner, and publication figures (`figures/fig1_v12.{pdf,png}` – `fig5_v12.{pdf,png}`). Unpublished manuscript prose and LaTeX sources are excluded prior to publication.

---

## Key Scientific Components & Verified Benchmarks

The current isolated-pulse results use Simstrat and GLM v3.0.5 in 22 lakes. At day 30 the OpenMix minus Onset means are +4.96 and +6.32 MJ/m². Nine lakes achieve the storage target in both models (+6.75 and +6.09 MJ/m²). GLM native ice occurs in 14 lakes. In the NLA panel, 450 visits to 200 lakes contribute bottom oxygen and 387 visits to 175 lakes contribute thermocline depth.

1. **Recurring seasonal experiment (Simstrat + AED2, 22 lakes)**
   - **Fixed atmospheric forcing ($+4\,^\circ\mathrm{C} \times 14\,\mathrm{d} = 56\,^\circ\mathrm{C\cdot d}$):** Across **22/22** lakes with strictly disjoint seasonal windows, winter density-minimum warming ("Overturn") retains more deep heat below the thermocline than spring stratification onset warming at **+7, +30, and +90 days** after pulse end (each exact two-sided Wilcoxon $P = 4.7684 \times 10^{-7}$; day-30 paired mean **$+6.87\ \mathrm{MJ\,m^{-2}}$**).
   - **Matched retained water-column heat storage ($+25.0 \pm 0.25\ \mathrm{MJ\,m^{-2}}$):** Across the **8** lakes meeting tolerance in both Overturn and Onset, day-30 deep-heat contrast averages **$+8.02\ \mathrm{MJ\,m^{-2}}$** (median $7.10$, IQR $3.87\text{--}12.08$, exact $P = 0.0078125$; 7 three-window lakes mean $+7.18\ \mathrm{MJ\,m^{-2}}$; post hoc $\pm 0.30\ \mathrm{MJ\,m^{-2}}$ sensitivity yields 10 pairs, $+8.42\ \mathrm{MJ\,m^{-2}}$, $P = 0.001953125$).
   - **An honest boundary on anoxia:** Under matched retained heat at common +30-day lag, cumulative hypolimnetic anoxic exposure shows weak statistical separation ($P = 0.625$, 4 nonzero pairs). Twelve cold dimictic lakes (median window air temperature $-11.31\,^\circ\mathrm{C}$) remain below $6.45\ \mathrm{MJ\,m^{-2}}$ even at $+16\,^\circ\mathrm{C}$ forcing.

2. **Optical–Oxygen Elasticity ($\gamma_i^*$) & Held-Out Cross-Hemisphere Blind Validation (22 + 16 Lakes)**
   - **Pure OLS scaling law (22 training lakes):**
     $$\ln \gamma_i^* = 0.2662 + 0.2616\,\mathrm{DO}_{\mathrm{bot}} - 0.7650\,\ln(z_{\max}) - 0.6048\,\ln(K_d)$$
     (leave-one-lake-out $\log\text{-}R^2 = 0.5803$, 140/154 signs, margin AUC $0.9341$, ratio AUC $0.9556$; cross-dose rank stability across $+25\%/+50\%/+100\%\,K_d$: Spearman $\rho = 0.922\text{--}0.934$).
   - **16 held-out lakes (8 Southern Hemisphere New Zealand + 8 US EPA NLA; field predictors frozen before simulation):**
     - Preserves relative lake ranking (**Spearman $\rho = 0.662$**; fixed-dose AUCs $0.795$ at $\gamma=0.25$ and $0.833$ at $\gamma=0.50$ vs. depth-only $0.372/0.635$).
     - **Absolute threshold transfer fails** ($\log\text{-}R^2 = -0.805$; 67/80 signs vs. 72/80 for depth alone, paired lake sign-flip $P = 0.307$). Forensic error decomposition (`data/v11_gamma_star_unseen16_diagnostic.csv`) attributes **66.2%** of squared log error to 3 US lakes (`U08` 37.2%, `U06` 19.8%, `U07` 9.2%), whereas Southern Hemisphere NZ shows positive regional $\log\text{-}R^2 = +0.252$ despite baseline calibration error.

3. **Multi-Continent Observational & Optical Classification Audits**
   - **US EPA NLA ($N = 708$ lakes, 910 visits, `geo_key`-clustered OLS):** Algal darkening ($\ln\mathrm{Chl\text{-}a}$) was associated with reduced $H_{17}$ ($\beta = -1.356\ \mathrm{m}, P = 4.79\times 10^{-11}$), whereas humic darkening ($\ln\mathrm{Color}$) was associated with cooler bottom water ($\beta = -0.840\,^\circ\mathrm{C}, P = 2.37\times 10^{-6}$) without net $H_{17}$ collapse ($\beta = +0.010\ \mathrm{m}, P = 0.966$); among extreme dark lakes ($K_d \ge 0.85\ \mathrm{m}^{-1}$, excluding 6 switchers), 26/80 humic-dark vs. 7/76 algal-dark lakes retain $H_{17} > 0$ (Fisher $P = 3.76\times 10^{-4}$).
   - **New Zealand LERNZdb (Southern Hemisphere):** Complete 931-ID accession ledger -> 911 parsed summaries -> 904 distinct profiles (902 lake-assigned, 2 ambiguous cross-lake profiles audited via 4-way sensitivity), 9-lake $\ln K_d$–bottom DO $r = -0.869$ (leave-one-lake-out $-0.931$ to $-0.830$), median 96.0% surface-to-bottom seasonal attenuation, and 36-cluster lake–hydroyear sensitivity.
   - **Asia, Europe & North America Ecological Archives:** Lake Biwa KU1 (58 May–Nov casts across 10 years, year-clustered $t_9$ $P = 1.31\times 10^{-4}$; $8!$ permutation $P = 0.0218$), Lake Mashu (77 JJA days), Northern L1 summer profiles (201/221/303 strata), US 5-state natural summerkills (`IA, DE, GA, MN, WI`; $N = 201$) vs. Wisconsin pathogen negative controls, Sweden SLU catch-rate slopes (345 lakes, 1,892 observations) & 126-lake in-fold CV, and 722-lake CMIP6 management scenarios.

---

## Publication Figures

| Figure | Description | Preview |
|---|---|---|
| **Fig. 1** | Simstrat winter ice and GLM–Simstrat isolated-pulse comparisons, Lake Biwa KU1, and NZ Rotoiti–Rotoma oxygen profiles | [fig1_v12.png](figures/fig1_v12.png) · [PDF](figures/fig1_v12.pdf) |
| **Fig. 2** | Multi-dose $\gamma_i^*$, 16-lake field-input blind validation (`U06`/`U08` diagnostics), realized benthic flux, and NZ PAR–DO | [fig2_v12.png](figures/fig2_v12.png) · [PDF](figures/fig2_v12.pdf) |
| **Fig. 3** | Northern L1 profiles, NZ single-cast anomaly & winter clock, US 5-state fish kills, and Swedish cold-water catch rates | [fig3_v12.png](figures/fig3_v12.png) · [PDF](figures/fig3_v12.pdf) |
| **Fig. 4** | Optical classification of extreme dark lakes ($K_d \ge 0.85\ \mathrm{m}^{-1}$), NLA `geo_key`-clustered slopes, and cross-continental transfer | [fig4_v12.png](figures/fig4_v12.png) · [PDF](figures/fig4_v12.pdf) |
| **Fig. 5** | 722-lake baseline refuge loss, regional targeted phosphorus scenario, and CMIP6 SSP2-4.5 / SSP5-8.5 trajectories | [fig5_v12.png](figures/fig5_v12.png) · [PDF](figures/fig5_v12.pdf) |

---

## Repository Structure

```text
OxyStrata/
├── reproduce.py                  # One-command reproducibility CLI (fast & --full-pde modes)
├── requirements.txt              # Python dependencies
├── LICENSE                       # MIT (OxyStrata code) + third-party notices
├── V12_Execution_Summary.md      # Generated summary from staged results
├── scripts/
│   ├── v11_simstrat.py           # Simstrat v3.05 + AED2 case writer, daily metrics & cache hashing
│   ├── v11_run_seasonal_diode.py # 22-lake Protocol A (+56 °C·d) & Protocol B (+25 MJ m^-2) runner
│   ├── v11_run_gamma_star_and_unseen16.py # Pure-OLS gamma*, multi-dose Kd, and 16-lake blind suite
│   ├── v11_clean_field_archives.py        # NZ, NLA, Biwa, Mashu, L1, US kills, Sweden & CMIP6 audits
│   ├── v11_report.py             # Round-trip replay, diagnostics, and summary generator
│   ├── v12_run_simstrat_closure.py, v12_run_glm_diode.py
│   ├── v12_run_nla_longitudinal.py, v12_report.py
│   ├── v12_plot_common.R         # Shared theme and PDF/PNG exporter
│   └── plot_v12_fig[1-5].R       # Pure-R figure scripts for Figs. 1–5
├── data/
│   ├── v11_*.csv                 # 44 reproducible V11/V11.1 output & diagnostic tables
│   ├── v12_*.csv                 # Two-model diagnostics, pulses, realized oxygen flux and NLA panels
│   └── ...                       # Upstream inputs for field and physical analyses
├── v11_assets/
│   ├── simstrat_win_305.exe      # Official Eawag Simstrat v3.05 Windows release (GPL-3.0; banner 3.04 + AED2)
│   ├── pde_22lakes_calibrated_manifest.csv
│   ├── glm_305/                  # UWA GLM 3.0.5 Windows executable and runtime libraries
│   ├── nasa_met_22lakes/         # Daily NASA POWER MERRA-2 forcing JSONs (22 training lakes)
│   ├── unseen16_validation/      # 16 held-out lake manifest + daily NASA POWER forcing JSONs
│   ├── nz_raw/                   # Staged LERNZdb catalog, 1-m profiles, duplicate metadata & NZ weather
│   ├── nla_s2_raw/               # Staged EPA NLA 2007–2022 & Landsat OLI / Sentinel-2 optics tables
│   └── biwa_raw/                 # Staged Lake Biwa KU1 CTD workbook
└── figures/
    └── fig[1-5]_{v12,ng}.{pdf,png}    # Vector PDF + 300-DPI PNG publication figures
```

---

## Quickstart Reproduction

### 1. Environment Setup

- **Python 3.12+** (tested on Python 3.12.3):
  ```bash
  pip install -r requirements.txt
  ```
- **R 4.2+** (for regenerating Figs. 1–5):
  ```r
  install.packages(c("ggplot2", "dplyr", "tidyr", "cowplot", "ggrepel", "maps", "scales"))
  ```

### Reproduce the V12.1 publication

Run `python reproduce.py` in the project root. The default route replays the field analyses and three-cycle NLA panel, writes the primary and extended TeX values, renders `figures/fig1_v12` through `figures/fig5_v12` and their `_ng` copies in PDF and 300-dpi PNG, and verifies production. Use `--skip-figures` to retain existing figures. The double-blind sources and reviewer archive are available in the submission workspace. When manuscript PDFs are absent, the public command still checks staged results and figures.

The physical inputs are the staged Simstrat isolated pulses, ice and flux diagnostics, realized sediment oxygen fluxes, GLM v3.0.5 baseline and isolated pulses, and two-model comparisons in `data/v12_*.csv`. The NLA FE and endpoint-difference tables use 2012, 2017 and 2022. The two climate tables contain five-GCM ensemble summaries. Per-member lake trajectories are unavailable here.

For the optional physical rerun, use `python reproduce.py --full-pde`. This invokes the recurring seasonal experiment, optical/held-out suite, Simstrat isolated pulses and GLM v3.0.5 isolated pulses. On other platforms supply compatible executables using `OXYSTRATA_SIMSTRAT_EXE` and `OXYSTRATA_GLM_EXE`. The bundled Windows GLM executable requires the adjacent runtime libraries.

For manuscript production install XeLaTeX, BibTeX, naturemag.bst, Libertinus Serif/Math, Noto Sans, Latin Modern Mono and LXGW Neo ZhiSong. The Chinese captions use the staged Noto Sans SC fonts. Run `python scripts/build_manuscripts.py`, then `python scripts/stage_anonymous_reviewer_bundle.py` and `python scripts/verify_v12_production.py`. The anonymous review copy is in `.v11_work/anonymous_reviewer_bundle/`.

## Integrity Checksums (SHA-256)

| Artifact | SHA-256 |
|---|---|
| `data/v11_gamma_star_unseen16_predictions_frozen.csv` | `ce54b9c7152438cc59f35e47c3c94afca87cdf2d23ad4fdb8f573d8ff4f43b90` |
| `v11_assets/simstrat_win_305.exe` (Eawag release `v3.05`, startup banner `3.04 + AED2`) | `03682a78bf1a6bfb31140b33f91b54e527a2ae01e1616ac2b4437f0c19d4f363` |

---

## Data Provenance & Attribution

| Component | Upstream Source / Documentation |
|---|---|
| **Simstrat + AED2 & GLM** | Eawag Applied System Analysis Simstrat ([GitHub release `v3.05`](https://github.com/Eawag-AppliedSystemAnalysis/Simstrat/releases/tag/v3.05), GPL-3.0; Gaudard et al. 2019 *GMD*), UWA AED2 Oxygen Module ([`aed2_oxygen`](https://aed.see.uwa.edu.au/research/models/AED/aed_oxygen.html)), & UWA General Lake Model GLM v3.0.5 (`v11_assets/glm_305/`, GPL-3.0; Hipsey et al. 2019 *GMD*) |
| **Daily Meteorological Forcing** | NASA POWER / MERRA-2 daily meteorological series (2014–2023) |
| **US EPA National Lakes Assessment** | US EPA NLA 2007, 2012, 2017 & 2022 water quality & profile surveys ([epa.gov/national-aquatic-resource-surveys/nla](https://www.epa.gov/national-aquatic-resource-surveys/nla)) |
| **New Zealand Deep Profiles** | University of Waikato ERI / LERNZdb & Figshare individual release datasets (complete 931-ID accession ledger in `data/v11_nz_release_accessions.csv`) |
| **Lake Biwa & Lake Mashu** | Lake Biwa Station KU1 CTD workbook (Jiang 2026, Figshare DOI [`10.6084/m9.figshare.35024812.v2`](https://doi.org/10.6084/m9.figshare.35024812.v2), CC BY 4.0, file ID `71508703`, `v11_assets/biwa_raw/LakeBiwa_CTD.xlsx`) & NIES Japan GEMS/Water Lake Mashu mooring archive ([db.cger.nies.go.jp/gem](https://db.cger.nies.go.jp/gem/)) |
| **US Five-State Fish Kills** | Compiled IA DNR, DE DNREC, GA DNR, MN DNR & WI DNR records (MN/WI documented in Tye et al. 2022 *Limnol. Oceanogr. Lett.*, DOI `10.1002/lol2.10274`) |
| **Swedish Fisheries & Chemistry** | SLU NORS gillnet survey & SLU Miljödata-MVM national lake chemistry database |

---

## License

- **OxyStrata code & analysis scripts:** MIT License (see [LICENSE](LICENSE)).
- **Simstrat (`v11_assets/simstrat_win_305.exe`) & GLM (`v11_assets/glm_305/`):** GNU General Public License v3.0 (Eawag Applied System Analysis & University of Western Australia; see [GPL-3.0.txt](v11_assets/GPL-3.0.txt)).
- **Upstream datasets:** Governed by their respective original public-domain / CC-BY terms.
