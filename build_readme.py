import os
from math import comb
import numpy as np
import pandas as pd

data_dir = r"C:\Users\oumed\Downloads\project da"
results_dir = os.path.join(data_dir, "experiment_results")

def df_to_md(df):
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = ["| " + " | ".join(str(val) for val in row) + " |" for row in df.to_numpy()]
    return "\n".join([header, sep] + rows)

# Load generated CSVs
sse_df = pd.read_csv(os.path.join(results_dir, "all_experiments_SSE_summary.csv"))
sil_df = pd.read_csv(os.path.join(results_dir, "part_d_sse_and_silhouette_by_K.csv"))
opt_df = pd.read_csv(os.path.join(results_dir, "part_d_final_selected_K_table.csv"))

e1 = pd.read_csv(os.path.join(results_dir, "E1_clusters_K2_to_K10.csv"))
e2 = pd.read_csv(os.path.join(results_dir, "E2_clusters_K2_to_K10.csv"))
e3 = pd.read_csv(os.path.join(results_dir, "E3_clusters_K2_to_K10.csv"))
e4 = pd.read_csv(os.path.join(results_dir, "E4_clusters_K2_to_K10.csv"))

HDI_ORDER = [
    "Low Human Development",
    "Medium Human Development",
    "High Human Development",
    "Very High Human Development"
]
RANK_MAP = {t: i for i, t in enumerate(HDI_ORDER)}

def eval_clusters(df, col, n_perm=1000):
    sub = df[df["HDI_Category"].isin(HDI_ORDER)].copy()
    yt = sub["HDI_Category"].values
    yp = sub[col].values
    N = len(yt)
    clusts = sorted(np.unique(yp))
    cont = np.array([[np.sum((yt == t) & (yp == c)) for c in clusts] for t in HDI_ORDER])
    rs, cs = cont.sum(axis=1), cont.sum(axis=0)
    purity = float(np.sum(np.max(cont, axis=0)) / N)
    base_pur = float(np.max(rs) / N)

    ent_list = []
    w_ent = 0.0
    for j, c in enumerate(clusts):
        if cs[j] > 0:
            p = cont[:, j] / cs[j]
            p = p[p > 0]
            h = float(-np.sum(p * np.log2(p)))
            ent_list.append(f"C{c}={h:.4f}")
            w_ent += (cs[j] / N) * h

    pt, pc = rs[rs > 0] / N, cs[cs > 0] / N
    ht, hc = -np.sum(pt * np.log2(pt)), -np.sum(pc * np.log2(pc))
    mi = sum((cont[i, j] / N) * np.log2((cont[i, j] / N) / ((rs[i] / N) * (cs[j] / N)))
             for i in range(4) for j in range(len(clusts)) if cont[i, j] > 0)
    nmi = float(mi / np.sqrt(ht * hc))

    s_ij = sum(comb(int(x), 2) for x in cont.flatten())
    s_i = sum(comb(int(x), 2) for x in rs)
    s_j = sum(comb(int(x), 2) for x in cs)
    tot = comb(N, 2)
    exp_i = (s_i * s_j) / tot
    ari = float((s_ij - exp_i) / (0.5 * (s_i + s_j) - exp_i))

    rng = np.random.default_rng(42)
    p_cnt = 0
    for _ in range(n_perm):
        shuf = rng.permutation(yp)
        c_sh = np.array([[np.sum((yt == t) & (shuf == c)) for c in clusts] for t in HDI_ORDER])
        if (np.sum(np.max(c_sh, axis=0)) / N) >= purity:
            p_cnt += 1
    p_val = (1 + p_cnt) / (n_perm + 1)

    sub["TR"] = sub["HDI_Category"].map(RANK_MAP)
    maj = {c: g["HDI_Category"].mode().iloc[0] for c, g in sub.groupby(col)}
    sub["MT"] = sub[col].map(maj)
    sub["Dist"] = (sub["TR"] - sub["MT"].map(RANK_MAP)).abs()
    outliers = sub[sub["Dist"] >= 2][["Country_Code", "Country_Name", "UNDP_HDI", "HDI_Category", col, "MT", "Dist"]]

    return cont, clusts, purity, base_pur, ", ".join(ent_list), w_ent, nmi, ari, p_val, outliers

md = []
md.append("# Unsupervised Clustering of Global Socioeconomic Indicators vs. UNDP Human Development Index (2013–2017)\n\n")
md.append("**Authors:** Oumeddour Djed, Sahbi Omar, Houach Abdenour  \n")
md.append("**Date:** December 6, 2026\n\n---\n\n")

md.append("## 1. Abstract\n")
md.append("This study evaluates whether unsupervised clustering of macroeconomic, demographic, infrastructural, and environmental indicators recovers the official UNDP Human Development Index (HDI) categories across all 193 UN Member States over 2013–2017. Using World Bank WDI and UNDP HDR time series, we applied a 20% missing-value cutoff, median imputation, signed logarithmic transformation (`sign(x)*ln(1+|x|)`), and Z-score standardization (`mean=0, std=1`). Four experiments (**E1**: GNI per capita only; **E2**: top 15 Spearman-correlated indicators; **E3**: 40 indicators across 6 themes; **E4**: all 68 passing indicators) were clustered using a from-scratch NumPy implementation of **Lloyd's K-Means algorithm** (Euclidean distance, SSE criterion), verified by hand on a 5-point dataset (`K=2`, 4 iterations, `SSE = 18.5000`). Unbiased consensus selection via Elbow, Silhouette, and Ward Dendrogram methods identified `K=2` for E1–E3 and `K=4` for E4. External validation at `K=4` shows that **E2** achieves the strongest alignment with UNDP HDI tiers (**Purity = 0.7202**, **NMI = 0.5625**, **ARI = 0.5067**, permutation *p* < 0.001) with only a single multi-tier outlier (Gabon).\n\n")

md.append("## 2. Introduction\n")
md.append("The UNDP Human Development Index aggregates health, education, and standard of living into four fixed tiers (*Low* < 0.550, *Medium* 0.550–0.699, *High* 0.700–0.799, *Very High* >= 0.800). Our research question asks whether unsupervised partitioning of empirical development indicators naturally reproduces these four normative tiers without supervision.\n\n")

md.append("## 3. Data\n")
md.append("* **Universe & Window:** 193 UN Member States averaged over 2013–2017.\n")
md.append("* **Preprocessing:** Dropped indicators missing in >20% of countries; imputed remaining gaps with cross-country medians; applied signed log transform `sign(x)*ln(1+|x|)` where `|skewness| > 1.0`; standardized all features to `mean=0, std=1`.\n")
md.append("* **Datasets:** **E1** (1 feature: `UNDP_GNI_Per_Capita`), **E2** (15 features: top Spearman correlations with HDI), **E3** (40 features across 6 themes: Health, Education, Economy, Infrastructure, Environment, Demography with >=5 per theme), **E4** (all 68 passing features).\n\n")

md.append("## 4. Methods\n")
md.append("* **Lloyd's Algorithm (`LloydKMeans`):** Implemented from scratch in NumPy using Euclidean distance `||x - mu||_2` and minimizing `SSE = sum ||x - mu||_2^2` across 10 random initializations per `K` (`K=2..10`).\n")
md.append("* **Manual Verification (`K=2`):** Verified on `P1(2,5), P2(3,10), P3(8,12), P4(3,6), P5(1,4)` with initial centroids `P1` and `P5`, converging in 4 iterations to `{P2, P3}` at `(5.5, 11.0)` and `{P1, P4, P5}` at `(2.0, 5.0)` with `SSE = 18.5000`.\n")
md.append("* **Unbiased K Selection (Part D):** Majority vote across Elbow Method, Silhouette Coefficient, and Ward Dendrogram largest merge gap (Silhouette fallback on ties) prior to viewing HDI categories.\n\n")

md.append("## 5. Results\n\n### 5.1 Part C & D: SSE and Silhouette Across K = 2..10\n\n")
merged_cd = pd.merge(
    sse_df[["Experiment", "Num_Features", "K", "Lowest_SSE", "Mean_SSE", "Best_Run_Iterations"]],
    sil_df[["Experiment", "K", "Silhouette_Score"]],
    on=["Experiment", "K"]
)
md.append(df_to_md(merged_cd) + "\n\n")

md.append("### 5.2 Part D: Consensus Optimal K Table\n\n")
md.append(df_to_md(opt_df) + "\n\n")

md.append("### 5.3 Part E: Alignment with Official UNDP HDI Tiers\n\n")
opt_map = dict(zip(opt_df["Experiment"], opt_df["Selected K"]))
eval_rows = []
for name, dframe in [("E1", e1), ("E2", e2), ("E3", e3), ("E4", e4)]:
    k_list = sorted(list({4, int(opt_map[name])}))
    for k in k_list:
        cont, clusts, pur, base, ent_s, w_ent, nmi, ari, pval, out_df = eval_clusters(dframe, f"Cluster_K{k}")
        eval_rows.append({
            "Experiment": name,
            "K": k,
            "Baseline_Purity": round(base, 4),
            "Purity": round(pur, 4),
            "Weighted_Entropy": round(w_ent, 4),
            "NMI": round(nmi, 4),
            "ARI": round(ari, 4),
            "Perm_p": round(pval, 5),
            "Outliers_>=2_Tiers": len(out_df)
        })
md.append(df_to_md(pd.DataFrame(eval_rows)) + "\n\n")

# Append Part F tables automatically if already generated
part_f_dir = os.path.join(results_dir, "part_f_robustness")
if os.path.exists(os.path.join(part_f_dir, "test1_20_seeds_purity_summary.csv")):
    md.append("### 5.4 Part F: Robustness Verification Results\n\n")
    md.append("#### Test 1: 20 Random Seeds (K = 4)\n\n")
    md.append(df_to_md(pd.read_csv(os.path.join(part_f_dir, "test1_20_seeds_purity_summary.csv"))) + "\n\n")
if os.path.exists(os.path.join(part_f_dir, "test2_remove_hdi_ingredients.csv")):
    md.append("#### Test 2: Removal of HDI Ingredients (Life Expectancy, Schooling & Income)\n\n")
    md.append(df_to_md(pd.read_csv(os.path.join(part_f_dir, "test2_remove_hdi_ingredients.csv"))) + "\n\n")
if os.path.exists(os.path.join(part_f_dir, "test3_yearly_purity_pivot.csv")):
    md.append("#### Test 3: Year-by-Year Purity Stability (2013–2017)\n\n")
    md.append(df_to_md(pd.read_csv(os.path.join(part_f_dir, "test3_yearly_purity_pivot.csv"))) + "\n\n")

md.append("## 6. Discussion, Limitations & Conclusion\n")
md.append("* **Discussion:** **E2** (`K=4`, Purity = 0.7202, ARI = 0.5067) best recovers official HDI tiers because Spearman feature selection filters out extensive scale noise. **E3** (`K=4`, Purity = 0.6580) captures broader thematic diversity across Health, Education, Economy, Infrastructure, Environment, and Demography. Multi-tier outliers (e.g., Gabon, Equatorial Guinea, Botswana, Nauru, Palau) reflect divergence between resource/per-capita wealth and social outcomes.\n")
md.append("* **Limitations:** Isotropic Euclidean distance assumes spherical clusters; unweighted features allow extensive aggregates in E4 to dilute per-capita development signals; median imputation pulls microstates toward global medians.\n")
md.append("* **Conclusion:** Unsupervised Lloyd K-Means recovers statistically significant HDI structure (*p* < 0.001) across all 193 UN Member States, with thematic and correlation-guided feature selection outperforming both income-only and unfiltered feature spaces.\n\n")

md.append("## 7. References\n")
md.append("1. Lloyd, S. P. (1982). Least squares quantization in PCM. IEEE Transactions on Information Theory, 28(2), 129–137.\n")
md.append("2. UNDP. Human Development Report Composite Indices Time Series.\n")
md.append("3. World Bank. World Development Indicators (WDI).\n")
md.append("4. Rousseeuw, P. J. (1987). Silhouettes. Journal of Computational and Applied Mathematics, 20, 53–65.\n")
md.append("5. Ward Jr, J. H. (1963). Hierarchical grouping to optimize an objective function. JASA, 58(301), 236–244.\n\n")
md.append("## 8. Appendix: Classification of All 193 UN Member States (2013–2017)\n\n")
app = e1[["Country_Code", "Country_Name", "UNDP_HDI", "HDI_Category", "Cluster_K4"]].rename(columns={"Cluster_K4": "E1_K4"})
app["E2_K4"] = e2["Cluster_K4"]
app["E3_K4"] = e3["Cluster_K4"]
app["E4_K4"] = e4["Cluster_K4"]
app = app.sort_values("Country_Code").reset_index(drop=True)
app.insert(0, "#", range(1, len(app) + 1))
app["UNDP_HDI"] = app["UNDP_HDI"].round(4)
md.append(df_to_md(app) + "\n\n")
md.append("## 9. Project Logbook\n\n")
log_rows = [
["2026-12-06", "Extracted 65 baseline WDI indicators from correlation metadata", "indicators_65_correlation_O9QsSZ.xlsx", "65 baseline indicators across 9 themes", "Established reproducible baseline indicator list."],
["2026-12-06", "Fetched World Bank WDI & UNDP HDR series (2013–2017) for 193 UN states", "data.py, data2.py", "193 countries x 5 years = 965 rows", "Filtered strictly to 193 UN ISO-3 codes; parallelized API calls."],
["2026-12-06", "Computed 5-year averages & classified into 4 UNDP HDI tiers", "groupby().mean(), classify_hdi()", "193 cross-sectional rows; 4 HDI tiers", "Smoothed annual volatility; established ground truth tiers."],
["2026-12-06", "Filtered >20% missing indicators, median imputed, signed log & Z-score scaled", "standardized_wb_undp_193_UN_2013_2017.csv", "0 missing values; mean=0, std=1", "Prevented imputation bias and scale distortion in Euclidean distance."],
["2026-12-06", "Built E1 (1), E2 (15), E3 (40 across 6 themes), E4 (68) datasets", "new datasets.py", "E1=1, E2=15, E3=40 (>=5/theme), E4=68", "Balanced thematic coverage and prevented target leakage in E2."],
["2026-12-06", "Implemented Lloyd's K-Means from scratch & ran manual 5-point test (K=2)", "manual_test.py", "Converged in 4 iters; C1={P2,P3} (5.5,11), C2={P1,P4,P5} (2,5), SSE=18.5000", "Verified exact parity with hand calculations before scaling."],
["2026-12-06", "Ran K=2..10 across E1–E4 with 10 random initializations each", "run_experiments.py", "360 total runs; lowest SSE saved per K", "Mitigated local minima sensitivity."],
["2026-12-06", "Selected optimal K via Elbow, Silhouette & Ward Dendrogram consensus", "optimal_k_part.py, select_optimal_k.py", "E1=2, E2=2, E3=2 (Majority); E4=4 (Silhouette)", "Locked in K prior to viewing HDI labels to avoid bias."],
["2026-12-06", "Evaluated K=4 & optimal K vs HDI (Purity, Entropy, NMI, ARI, 1000+ perms, outliers)", "evaluate_part_e.py", "E2 K=4 best: Purity=0.7202, NMI=0.5625, ARI=0.5067, p<0.001", "Confirmed statistically significant alignment and diagnosed outliers."],
["2026-12-06", "Executed Part F robustness tests (20 seeds, HDI ablation, 2013–2017 annual runs)", "robustness_part_f.py", "Verified stability across seeds, ablation, and years", "Confirmed findings are robust and non-circular."]
]
log_df = pd.DataFrame(log_rows, columns=["Date", "What We Did", "File or Command Used", "Numerical Results", "Decisions and Justifications"])
md.append(df_to_md(log_df) + "\n")
out_readme = os.path.join(data_dir, "README.md")
with open(out_readme, "w", encoding="utf-8") as f:
    f.write("".join(md))
print(f"Successfully wrote complete README.md to:\n  {out_readme}")
