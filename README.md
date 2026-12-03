# OxyStrata (`SymMix-Oxy`)

**Unified Coupled Vertical Heat–Ice–Sediment–Oxygen Framework for Stratified Lakes**

**OxyStrata** (`SymMix-Oxy`) is a reproducible physical–biogeochemical modeling, ArcGIS `arcpy` WGS84 geospatial, and multi-network observational verification framework investigating how **sustained winter–spring warming gates**, **summer thermal stratification shielding**, and **two-stage ventilation–demand trade-offs** flip global lake deep-oxygen trajectories across Earth's thermal regimes.

> **Repository scope:** This public repository provides the unified FP64 coupled solver (`scripts/ng85_core/symmix_oxy_core.py`), machine-precision unit tests (`test_symmix_oxy_unit.py`), multi-network empirical and three-model benchmarking pipelines (`scripts/ng85_core/`), staged observational and 150-lake global datasets (`data/ng85_*`), WGS84 GIS shapefiles & real satellite basemaps (`v12_gis_wgs84/ng85_*`), 600-DPI 3D sign-flip surfaces & Origin-ready CSV matrices (`figures/panels_3d/`, `figures/origin_matrices/`), portable CSV verification (`scripts/ng85_verify_from_csv.py`), one-command reproduction runner (`reproduce.py`), and all four publication figures (`figures/fig1_v12.{pdf,png}` – `fig4_v12.{pdf,png}`). Unpublished manuscript prose and double-blind LaTeX sources (`tex/`, `Manuscript_*.pdf`) are excluded prior to publication.

---

## Core Scientific Architecture & Verified Results

1. **Multi-Network Observational Proof (3 Temperate–Boreal Networks: 16 Physical Lakes, 264 Station-Years, 263 Unique Physical Lake-Years, 262 Complete O₂-Inventory Lake-Years + 13 West Greenland Arctic Lakes)**
   - **Stage-1 spring oxygenation vs. thermal solubility:** Advancing spring ice-off by $+10\ \mathrm{d}$ increases spring bottom DO by **$+0.517\ \mathrm{mg\,L^{-1}}$** ($n = 262$, 15 lakes, $P_{\rm lake} = 0.013$) and saturation by **$+4.45$ percentage points** ($n = 246$, 13 lakes, $P_{\rm lake} = 0.013$), whereas freshwater oxygen solubility $C_{\rm sat}(T)$ (elevation-corrected Benson–Krause polynomial) is near-zero ($+0.0005\ \mathrm{mg\,L^{-1}}$, $n = 246$, $P_{\rm lake} = 0.986$).
   - **Winter–spring deep heat & earlier summer anoxia:** The same $+10\ \mathrm{d}$ earlier ice-off injects **$+11.42\ \mathrm{MJ\,m^{-2}}$** of late-summer deep heat ($n = 247$, $P_{\rm lake} = 4.4 \times 10^{-4}$), warms bottom water by $+0.347\,^\circ\mathrm{C}$ ($P_{\rm lake} = 2.1 \times 10^{-4}$), advances full-sample random-intercept censored AFT anoxia onset ($n = 264$, 45 left-, 173 interval-, 46 right-censored) by **$-3.35\ \mathrm{d}$** ($P_{\rm lake} = 0.0031$; fine-grid 1–2 d quadrature $-3.32\ \mathrm{d}, P \approx 0.0036$), and compresses cold-water habitat $H_{17}$ ($T < 17\,^\circ\mathrm{C}$, field $\text{DO} > 3\ \mathrm{mg\,L^{-1}}$) by **$-0.432\ \mathrm{m}$** ($n = 247$, $P_{\rm lake} = 0.013$). Deduplicating the duplicate Päijänne 1976 station yields virtually identical slopes ($+0.518\ \mathrm{mg\,L^{-1}}$, $+11.42\ \mathrm{MJ\,m^{-2}}$).
   - **Summer heatwave shielding:** Episodic 5-d summer heatwaves warm August surfaces ($+0.361\,^\circ\mathrm{C\,d^{-1}}$, $n = 245$, $P_{\rm lake} = 2.3 \times 10^{-6}$) with null bottom-DO impact ($+0.0144\ \mathrm{mg\,L^{-1}\,d^{-1}}$, $n = 263$, $P_{\rm lake} = 0.135$, 19,999-iteration permutation $P_{\rm perm} = 0.940$).

2. **Unified Coupled Solver (`SymMix-Oxy`) Verification & Honest Transfer Boundaries**
   - **6/6 Archived unit tests (verified on RTX 4060 & RTX 5090):** 365-d enthalpy closure $5.8 \times 10^{-10}\ \mathrm{MJ\,m^{-2}}$; 365-d O₂ mass closure $3.1 \times 10^{-10}\ \mathrm{g\,m^{-2}}$ (daily $5.9 \times 10^{-12}\ \mathrm{g\,m^{-2}}$); 30-min vs. 15-min August $T_{\rm bot}$ convergence $0.0147\,^\circ\mathrm{C}$ (zero ice-off shift); CPU–GPU tolerance-level agreement $2.8 \times 10^{-9}\,^\circ\mathrm{C}$; 10-yr production cumulative O₂ residual **$4.9 \times 10^{-9}\ \mathrm{g\,m^{-2}}$** (annualized 10-yr mean $4.9 \times 10^{-10}\ \mathrm{g\,m^{-2}\,yr^{-1}}$).
   - **Shared buoy-storm benchmark (219/219 real HF buoy storms, `WS10M = 1.0`, exact unclipped hypsography):** Frozen `SymMix-η` (30-min) achieves the lowest 3-d $\Delta h_{\rm ML}$ MAE (**$1.79\ \mathrm{m}$**, improving over constant-efficiency `Const-η0` $2.40\ \mathrm{m}$ by $-0.62\ \mathrm{m}$, lake-boot 95% CI $[-1.11, -0.17]$) and lowest 3-d profile $T$ RMSE (**$0.92\,^\circ\mathrm{C}$** vs. $1.18, 1.87, 1.79\,^\circ\mathrm{C}$); on the common-support subset ($n = 186$) for 3-d thermocline depth $z_{\rm th}$, `GLM v3.05` leads (**$1.02\ \mathrm{m}$**) ahead of `SymMix-η` ($1.06\ \mathrm{m}$), `Const-η0` ($1.24\ \mathrm{m}$), and `Simstrat` ($1.34\ \mathrm{m}$).
   - **Historical grouped outer cross-validation (262 visit-matched physical lake-years, exact straddling-layer $z_{\rm ref}$ parity $\le 1.5 \times 10^{-16}$):** Outperforms empirical AHOD on cross-network free bottom DO ($+57.4\%$ `SymMix-Oxy`, $+61.0\%$ `Simstrat+AED2`), anchored inventories ($+36.6\%$ LOLO / $+39.5\%$ LNO in `Simstrat`), and $K_d$-informed free inventories ($+37.0\%$ LOLO / $+28.1\%$ LOYO in `SymMix-Oxy`), while transparently disclosing `SymMix-Oxy`'s $-3.32\,^\circ\mathrm{C}$ cold bottom bias (RMSE $4.25\,^\circ\mathrm{C}$), unanchored cross-network inventory limits ($-55.6\%$ / $-48.4\%$), LOYO vs. known-lake median limits ($-371.8\%$ / $-253.0\%$), and near-zero coherent within-lake interannual DO anomaly skill (Spearman $\rho = 0.042\text{--}0.077$, Pearson $r = 0.002\text{--}0.045$).

3. **Global 150-Lake Four-Regime × Three-Demand-Level Three-Model Matrix (`SymMix-Oxy`, `Simstrat v3.05 + AED2`, `GLM v3.05`)**
   - **Sustained $+4\,^\circ\mathrm{C}$ winter–spring warming (8-yr paired; May–Nov SH) vs. isolated 5-d $+6\,^\circ\mathrm{C}$ summer heatwave (Aug 1–5 NH / Feb 1–5 SH):** All three engines converge on seasonal ice-off advance ($-27.0 / -24.5 / -24.0\ \mathrm{d}$ in Temp/Bor) and positive deep heat injection ($+9.30 / +12.69 / +2.29\ \mathrm{MJ\,m^{-2}}$; leverage-robust after dropping top-5 lakes), whereas 5-d $+6\,^\circ\mathrm{C}$ summer heatwaves warm surfaces ($+1.22$ to $+2.03\,^\circ\mathrm{C}$ across all regimes) while keeping **regime-median** minimum bottom-DO shifts within $\pm 0.15\ \mathrm{mg\,L^{-1}}$ across all 4 regimes and both oxygen solvers (individual exceedances: $2/150$ `SymMix` up to $2.47\ \mathrm{mg\,L^{-1}}$ and $17/150$ `Simstrat` up to $4.32\ \mathrm{mg\,L^{-1}}$ on late-summer minimum; $30/150$ `Simstrat` 10-d exceptions cluster in weakly stratified basins with median CTRL $\Delta T = 0.31\,^\circ\mathrm{C}$ vs. $14.43\,^\circ\mathrm{C}$ in the remaining 120 lakes).
   - **Global four-regime two-stage oxygen sign flip (spring-O₂ convergence $\rho = 0.857$, $140/150$ sign; $\Delta Q_h\ \rho = 0.798$, $144/149$ sign; ice-off $100\%$ across $112/112, 69/69, 69/69$ eligible pairs):**
     - **Temperate/Boreal ($n = 70$):** Strictly uncensored summer anoxia onset ($>$ calendar May 15) advances **$-7.67 / -6.00\ \mathrm{d}$** ($27 / 64$ lakes) while total calendar-year anoxic days fall ($-15.62 / -3.44\ \mathrm{d}$) alongside shorter winter ice cover.
     - **Arctic/Subarctic short-isolation ($n = 30$):** Persistent **net late-summer O₂ gain** (**$93.3\text{–}96.7\%$** at $F_{\rm sed} = -40$, $96.7\text{–}100.0\%$ at $-80$, $86.7\text{–}70.0\%$ at $-15$) and strongly fewer annual anoxic days ($-12.50 / -26.50\ \mathrm{d}$).
     - **High-Alpine ($n = 20$):** Regime transition boundary ($85.0\%$ vs. $50.0\%$ net gain at $-40$).
     - **Marginal-ice / Warm-Monomictic controls ($n = 30$; $4/3/2$ lakes with transient control ice):** **Complete spring-O₂ reversal ($0/30$ positive in both models across all 3 $F_{\rm sed}$ levels)**, severe net deoxygenation ($-8.09 / -5.82\ \mathrm{g\,m^{-2}}$), and expanded annual anoxia (**$+14.00 / +25.50\ \mathrm{d\,yr^{-1}}$**).

4. **Independent Ecological Corroboration**
   - Northern L1 vertical profiles ($6,112\text{–}7,782$ casts): surface water heatwaves collapse upper habitat ($H_{20}$ OR $= 1.55$, $H_{17}$ OR $= 1.29$) with null bottom anoxia (OR $= 1.035$, $P = 0.299$).
   - US 5-state Jul–Sep natural summerkills ($n = 201$): strongly associated with early spring advance (OR $= 1.50$, $P = 1.5 \times 10^{-10}$; MN+WI OR $= 1.80$) vs. non-significant 5-d HW (OR $= 1.09$, $P = 0.130$) and WI pathogen negative controls ($n = 172$, OR $= 0.85$, $P = 0.071$).
   - Sweden 345-lake cold-water fish CPUE ($n = 1,892$ surveys): chronic non-heatwave summer warming ($T \le P_{90}$) lowers $\log(\text{CPUE})$ ($\beta = -0.141$ to $-0.162$, $P = 0.004\text{–}0.005$) while acute heatwave excess ($T > P_{90}$) is non-negative.

---

## Publication Figures (R + ArcPy WGS84 + 600-DPI 3D Surfaces)

| Figure | Description | Preview |
|---|---|---|
| **Fig. 1** | ArcPy WGS84 150-lake four-regime global map, 3 real Esri satellite insets, dense 365-day `SymMix-Oxy` trajectories, and station-year spring oxygenation vs. solubility | [fig1_v12.png](figures/fig1_v12.png) · [PDF](figures/fig1_v12.pdf) |
| **Fig. 2** | Multi-network exact lake-CR1 $t$-ratios, 3-model 120-lake deep-heat violins, 150-lake stratification shielding scatter, and 219/186-storm mixing benchmark | [fig2_v12.png](figures/fig2_v12.png) · [PDF](figures/fig2_v12.pdf) |
| **Fig. 3** | Twin 600-DPI 3D oxygen sign-flip surfaces (`Simstrat+AED2` & `SymMix-Oxy`), two-stage decomposition phase plane, and 4-regime × 3-$F_{\rm sed}$ heatmap | [fig3_v12.png](figures/fig3_v12.png) · [PDF](figures/fig3_v12.pdf) |
| **Fig. 4** | Row-level CSV-backed grouped-CV O₂ skill, 150-lake independent PDE convergence with exact denominators, L1 & US 5-state fishkills, and Sweden 345-lake CPUE | [fig4_v12.png](figures/fig4_v12.png) · [PDF](figures/fig4_v12.pdf) |

---

## Quickstart Reproduction

```bash
pip install -r requirements.txt
python reproduce.py
# Include live 6/6 machine-precision SymMix-Oxy unit tests:
python reproduce.py --unit-tests
```

`python reproduce.py` verifies `SHA256SUMS.txt` (when present), independently recomputes Phase 1, 219/186-storm, row-level grouped-CV, and 150-lake three-model statistics from staged CSVs (`scripts/ng85_verify_from_csv.py`), regenerates the 600-DPI 3D surfaces and Origin CSV matrices (`scripts/ng85_render_3d_from_csv.py`), exports verified manuscript macros, and renders all four publication figures.

## License

- **OxyStrata / `SymMix-Oxy` code & analysis scripts:** MIT License (see [LICENSE](LICENSE)).
- **Simstrat & GLM reference executables:** GNU General Public License v3.0 (Eawag Applied System Analysis / UWA Aquatic Ecodynamics; see `v11_assets/GPL-3.0.txt`).
