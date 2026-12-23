import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import wbgapi as wb

output_dir = r"C:\Users\oumed\Downloads\project da"
std_csv = os.path.join(output_dir, "standardized_wb_undp_193_UN_2013_2017.csv")

# 1. Load your existing standardized dataset
print(f"Loading standardized dataset: {std_csv}")
df = pd.read_csv(std_csv)

meta_cols = ["Country_Code", "Country_Name", "UNDP_HDI", "HDI_Category"]
un_193_iso3 = df["Country_Code"].tolist()

# ---------------------------------------------------------
# 2. Fetch high-coverage World Bank indicators (2013-2017)
# so every theme in E3 has at least 5 valid indicators
# ---------------------------------------------------------
extra_wb_indicators = [
    # Health
    "SP.DYN.IMRT.IN",     # Mortality rate, infant (per 1,000 live births)
    "SH.DYN.MORT",        # Mortality rate, under-5 (per 1,000 live births)
    "SH.XPD.CHEX.GD.ZS",  # Current health expenditure (% of GDP)
    "SH.XPD.CHEX.PC.CD",  # Current health expenditure per capita (current US$)
    "SH.IMM.MEAS",        # Immunization, measles (% of children ages 12-23 months)
    "SH.H2O.BASW.ZS",     # People using at least basic drinking water services (% of pop)
    "SH.STA.BASS.ZS",     # People using at least basic sanitation services (% of pop)

    # Education
    "SE.PRM.ENRR",        # School enrollment, primary (% gross)
    "SE.SEC.ENRR",        # School enrollment, secondary (% gross)
    "SE.TER.ENRR",        # School enrollment, tertiary (% gross)
    "SE.XPD.TOTL.GD.ZS",  # Government expenditure on education, total (% of GDP)
    "SE.PRM.CMPT.ZS",     # Primary completion rate, total (% of relevant age group)

    # Infrastructure
    "EG.ELC.ACCS.ZS",     # Access to electricity (% of population)
    "IT.NET.USER.ZS",     # Individuals using the Internet (% of population)
    "IT.CEL.SETS.P2",     # Mobile cellular subscriptions (per 100 people)
    "IT.MLT.MAIN.P2",     # Fixed telephone subscriptions (per 100 people)
    "IS.AIR.PSGR",        # Air transport, passengers carried
    "IS.AIR.DPRT",        # Air transport, registered carrier departures worldwide

    # Environment
    "EN.ATM.CO2E.PC",     # CO2 emissions (metric tons per capita)
    "EG.FEC.RNEW.ZS",     # Renewable energy consumption (% of total final energy)
    "AG.LND.FRST.ZS",     # Forest area (% of land area)
    "AG.LND.ARBL.ZS",     # Arable land (% of land area)
    "AG.LND.AGRI.ZS",     # Agricultural land (% of land area)
    "ER.PTD.TOTL.ZS",     # Terrestrial and marine protected areas (% of total territorial area)

    # Demography
    "EN.POP.DNST",        # Population density (people per sq. km of land area)
    "SP.DYN.TFRT.IN"      # Fertility rate, total (births per woman)
]

missing_extra = [c for c in extra_wb_indicators if c not in df.columns]

if missing_extra:
    print(f"Fetching {len(missing_extra)} thematic indicators from World Bank in parallel...")
    batches = [missing_extra[i:i + 6] for i in range(0, len(missing_extra), 6)]

    def fetch_batch(batch):
        return wb.data.DataFrame(
            batch,
            economy=un_193_iso3,
            time=range(2013, 2018),
            columns="series",
            numericTimeKeys=True
        )

    with ThreadPoolExecutor(max_workers=6) as executor:
        wb_extra_raw = pd.concat(list(executor.map(fetch_batch, batches)), axis=1).reset_index()

    wb_extra_raw.rename(columns={"economy": "Country_Code", "time": "Year"}, inplace=True)

    # Apply the exact same preprocessing pipeline: 5-yr mean -> <=20% missing -> median -> signed log -> Z-score
    wb_extra_avg = wb_extra_raw.drop(columns=["Year"]).groupby("Country_Code", as_index=False).mean(numeric_only=True)
    valid_extra = [c for c in missing_extra if c in wb_extra_avg.columns and (wb_extra_avg[c].isna().mean() * 100) <= 20]
    wb_extra_clean = wb_extra_avg[["Country_Code"] + valid_extra].copy()

    wb_extra_clean[valid_extra] = wb_extra_clean[valid_extra].fillna(wb_extra_clean[valid_extra].median())
    for col in valid_extra:
        if abs(wb_extra_clean[col].skew()) > 1.0:
            wb_extra_clean[col] = np.sign(wb_extra_clean[col]) * np.log1p(np.abs(wb_extra_clean[col]))

    wb_extra_clean[valid_extra] = (
        (wb_extra_clean[valid_extra] - wb_extra_clean[valid_extra].mean())
        / wb_extra_clean[valid_extra].std(ddof=0)
    )

    df = pd.merge(df, wb_extra_clean, on="Country_Code", how="left")
    print(f"Added {len(valid_extra)} standardized indicators (passed <=20% missing filter).")

all_valid_indicators = [c for c in df.columns if c not in meta_cols]

# ---------------------------------------------------------
# E1: GNI per capita only
# ---------------------------------------------------------
e1_candidates = ["UNDP_GNI_Per_Capita", "NY.GNP.PCAP.CD", "NY.GDP.PCAP.CD"]
e1_col = next((c for c in e1_candidates if c in df.columns), None)
E1 = df[meta_cols + [e1_col]].copy()
E1.to_csv(os.path.join(output_dir, "E1_gni_per_capita.csv"), index=False)

# ---------------------------------------------------------
# E2: Top 15 indicators most strongly correlated with HDI (Spearman)
# ---------------------------------------------------------
EXCLUDE_HDI_COMPONENTS = True
hdi_components = {
    "UNDP_Life_Expectancy",
    "UNDP_School_Life_Expectancy",
    "UNDP_Mean_Years_Schooling",
    "UNDP_GNI_Per_Capita"
}
e2_pool = [c for c in all_valid_indicators if not (EXCLUDE_HDI_COMPONENTS and c in hdi_components)]
ranked_features = df[e2_pool].rank()
ranked_hdi = df["UNDP_HDI"].rank()
spearman_corrs = ranked_features.apply(lambda s: s.corr(ranked_hdi, method="pearson"))
top15_cols = spearman_corrs.abs().sort_values(ascending=False).head(15).index.tolist()

E2 = df[meta_cols + top15_cols].copy()
E2.to_csv(os.path.join(output_dir, "E2_top15_spearman_hdi.csv"), index=False)

# ---------------------------------------------------------
# E3: ~40 indicators across 6 themes (AT LEAST 5 indicators per theme)
# ---------------------------------------------------------
themes_6 = {
    "1_Health": [
        "UNDP_Life_Expectancy", # Life expectancy at birth (years)
        "SP.DYN.IMRT.IN",       # Infant mortality rate (per 1,000 live births)
        "SH.DYN.MORT",          # Under-5 mortality rate (per 1,000 live births)
        "SH.XPD.CHEX.GD.ZS",    # Current health expenditure (% of GDP)
        "SH.IMM.MEAS",          # Measles immunization (% of children 12-23 mos)
        "SH.H2O.BASW.ZS",       # Basic drinking water services (% of pop)
        "SH.STA.BASS.ZS"        # Basic sanitation services (% of pop)
    ],
    "2_Education": [
        "UNDP_School_Life_Expectancy", # Expected years of schooling
        "UNDP_Mean_Years_Schooling",   # Mean years of schooling
        "SE.PRM.ENRR",                 # Primary school enrollment (% gross)
        "SE.SEC.ENRR",                 # Secondary school enrollment (% gross)
        "SE.TER.ENRR",                 # Tertiary school enrollment (% gross)
        "SE.XPD.TOTL.GD.ZS",           # Government education expenditure (% of GDP)
        "SE.PRM.CMPT.ZS"               # Primary completion rate (%)
    ],
    "3_Economy": [
        "NY.GDP.PCAP.CD",       # GDP per capita (current US$)
        "NY.GDP.MKTP.KD.ZG",    # GDP growth (annual %)
        "NV.AGR.TOTL.ZS",       # Agriculture value added (% of GDP)
        "NV.IND.TOTL.ZS",       # Industry value added (% of GDP)
        "NV.SRV.TOTL.ZS",       # Services value added (% of GDP)
        "NE.CON.PRVT.ZS",       # Household final consumption (% of GDP)
        "NE.GDI.TOTL.ZS",       # Gross capital formation (% of GDP)
        "NY.GDS.TOTL.ZS",       # Gross domestic savings (% of GDP)
        "FP.CPI.TOTL.ZG",       # Inflation, consumer prices (annual %)
        "FS.AST.PRVT.GD.ZS",    # Domestic credit to private sector (% of GDP)
        "SL.UEM.TOTL.ZS",       # Unemployment, total (% of labor force)
        "SL.TLF.CACT.ZS",       # Labor force participation rate (%)
        "NE.TRD.GNFS.ZS",       # Trade (% of GDP)
        "BN.CAB.XOKA.GD.ZS",    # Current account balance (% of GDP)
        "BX.KLT.DINV.WD.GD.ZS"  # Foreign direct investment, net inflows (% of GDP)
    ],
    "4_Infrastructure": [
        "EG.ELC.ACCS.ZS",       # Access to electricity (% of pop)
        "IT.NET.USER.ZS",       # Internet users (% of pop)
        "IT.CEL.SETS.P2",       # Mobile cellular subscriptions (per 100 people)
        "IT.MLT.MAIN.P2",       # Fixed telephone subscriptions (per 100 people)
        "IS.AIR.PSGR",          # Air transport, passengers carried
        "IS.AIR.DPRT"           # Air transport, carrier departures
    ],
    "5_Environment": [
        "EN.ATM.CO2E.PC",       # CO2 emissions (metric tons per capita)
        "EG.FEC.RNEW.ZS",       # Renewable energy consumption (% of total)
        "AG.LND.FRST.ZS",       # Forest area (% of land area)
        "AG.LND.ARBL.ZS",       # Arable land (% of land area)
        "AG.LND.AGRI.ZS",       # Agricultural land (% of land area)
        "ER.PTD.TOTL.ZS"        # Terrestrial & marine protected areas (% of total)
    ],
    "6_Demography": [
        "SP.POP.TOTL",          # Population, total
        "SP.POP.TOTL.FE.ZS",    # Population, female (% of total)
        "SP.POP.GROW",          # Population growth (annual %)
        "SP.URB.TOTL.IN.ZS",    # Urban population (% of total)
        "SP.URB.GROW",          # Urban population growth (annual %)
        "EN.POP.DNST",          # Population density (people per sq. km)
        "SP.DYN.TFRT.IN"        # Fertility rate, total (births per woman)
    ]
}

# Cap each theme cleanly if needed so total stays right around ~40 indicators while guaranteeing >= 5 per theme
TARGET_MAX_PER_THEME = {
    "1_Health": 5,
    "2_Education": 5,
    "3_Economy": 15,
    "4_Infrastructure": 5,
    "5_Environment": 5,
    "6_Demography": 5
}
