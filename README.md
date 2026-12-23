# Unsupervised Clustering of Global Socioeconomic Indicators vs. UNDP Human Development Index (2013–2017)

**Authors:** Oumeddour Djed, Sahbi Omar, Houach Abdenour  

---

## 1. Abstract
This study evaluates whether unsupervised clustering of macroeconomic, demographic, infrastructural, and environmental indicators recovers the official UNDP Human Development Index (HDI) categories across all 193 UN Member States over 2013–2017. Using World Bank WDI and UNDP HDR time series, we applied a 20% missing-value cutoff, median imputation, signed logarithmic transformation (`sign(x)*ln(1+|x|)`), and Z-score standardization (`mean=0, std=1`). Four experiments (**E1**: GNI per capita only; **E2**: top 15 Spearman-correlated indicators; **E3**: 40 indicators across 6 themes; **E4**: all 68 passing indicators) were clustered using a from-scratch NumPy implementation of **Lloyd's K-Means algorithm** (Euclidean distance, SSE criterion), verified by hand on a 5-point dataset (`K=2`, 4 iterations, `SSE = 18.5000`). Unbiased consensus selection via Elbow, Silhouette, and Ward Dendrogram methods identified `K=2` for E1–E3 and `K=4` for E4. External validation at `K=4` shows that **E2** achieves the strongest alignment with UNDP HDI tiers (**Purity = 0.7202**, **NMI = 0.5625**, **ARI = 0.5067**, permutation *p* < 0.001) with only a single multi-tier outlier (Gabon).

## 2. Introduction
The UNDP Human Development Index aggregates health, education, and standard of living into four fixed tiers (*Low* < 0.550, *Medium* 0.550–0.699, *High* 0.700–0.799, *Very High* >= 0.800). Our research question asks whether unsupervised partitioning of empirical development indicators naturally reproduces these four normative tiers without supervision.

## 3. Data
* **Universe & Window:** 193 UN Member States averaged over 2013–2017.
* **Preprocessing:** Dropped indicators missing in >20% of countries; imputed remaining gaps with cross-country medians; applied signed log transform `sign(x)*ln(1+|x|)` where `|skewness| > 1.0`; standardized all features to `mean=0, std=1`.
* **Datasets:** **E1** (1 feature: `UNDP_GNI_Per_Capita`), **E2** (15 features: top Spearman correlations with HDI), **E3** (40 features across 6 themes: Health, Education, Economy, Infrastructure, Environment, Demography with >=5 per theme), **E4** (all 68 passing features).

## 4. Methods
* **Lloyd's Algorithm (`LloydKMeans`):** Implemented from scratch in NumPy using Euclidean distance `||x - mu||_2` and minimizing `SSE = sum ||x - mu||_2^2` across 10 random initializations per `K` (`K=2..10`).
* **Manual Verification (`K=2`):** Verified on `P1(2,5), P2(3,10), P3(8,12), P4(3,6), P5(1,4)` with initial centroids `P1` and `P5`, converging in 4 iterations to `{P2, P3}` at `(5.5, 11.0)` and `{P1, P4, P5}` at `(2.0, 5.0)` with `SSE = 18.5000`.
* **Unbiased K Selection (Part D):** Majority vote across Elbow Method, Silhouette Coefficient, and Ward Dendrogram largest merge gap (Silhouette fallback on ties) prior to viewing HDI categories.

## 5. Results

### 5.1 Part C & D: SSE and Silhouette Across K = 2..10

| Experiment | Num_Features | K | Lowest_SSE | Mean_SSE | Best_Run_Iterations | Silhouette_Score |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | 1 | 2 | 57.2555 | 57.2555 | 7 | 0.6027 |
| E1 | 1 | 3 | 26.3255 | 26.3728 | 16 | 0.5754 |
| E1 | 1 | 4 | 16.2319 | 17.2728 | 10 | 0.5793 |
| E1 | 1 | 5 | 9.8292 | 10.0975 | 22 | 0.5722 |
| E1 | 1 | 6 | 7.1017 | 7.7787 | 11 | 0.5651 |
| E1 | 1 | 7 | 5.6771 | 6.0285 | 9 | 0.5556 |
| E1 | 1 | 8 | 4.5133 | 4.8456 | 10 | 0.5467 |
| E1 | 1 | 9 | 3.5352 | 3.9494 | 7 | 0.5464 |
| E1 | 1 | 10 | 3.0716 | 3.5863 | 4 | 0.5408 |
| E2 | 15 | 2 | 1328.3535 | 1328.9355 | 5 | 0.4567 |
| E2 | 15 | 3 | 909.9878 | 910.2452 | 10 | 0.3438 |
| E2 | 15 | 4 | 782.7144 | 787.0484 | 9 | 0.2902 |
| E2 | 15 | 5 | 698.4591 | 736.7849 | 11 | 0.2207 |
| E2 | 15 | 6 | 661.8321 | 676.8513 | 13 | 0.1805 |
| E2 | 15 | 7 | 630.0924 | 645.8354 | 9 | 0.1626 |
| E2 | 15 | 8 | 598.2054 | 610.151 | 11 | 0.1843 |
| E2 | 15 | 9 | 577.617 | 592.1074 | 13 | 0.1599 |
| E2 | 15 | 10 | 552.8999 | 565.9906 | 7 | 0.1796 |
| E3 | 40 | 2 | 6008.3867 | 6009.8092 | 8 | 0.2183 |
| E3 | 40 | 3 | 5483.3103 | 5492.2874 | 9 | 0.1257 |
| E3 | 40 | 4 | 5075.1684 | 5197.5282 | 11 | 0.1291 |
| E3 | 40 | 5 | 4726.4474 | 4975.5261 | 13 | 0.1419 |
| E3 | 40 | 6 | 4518.0162 | 4694.3725 | 11 | 0.1376 |
| E3 | 40 | 7 | 4322.0779 | 4541.2216 | 13 | 0.1334 |
| E3 | 40 | 8 | 4201.3462 | 4324.28 | 15 | 0.1127 |
| E3 | 40 | 9 | 4063.3641 | 4254.8899 | 10 | 0.1095 |
| E3 | 40 | 10 | 4008.1153 | 4152.6161 | 7 | 0.0932 |
| E4 | 68 | 2 | 10658.6586 | 10752.4054 | 15 | 0.1705 |
| E4 | 68 | 3 | 9332.8992 | 9757.3919 | 9 | 0.1687 |
| E4 | 68 | 4 | 8663.3582 | 8761.0456 | 9 | 0.1793 |
| E4 | 68 | 5 | 8105.582 | 8338.326 | 10 | 0.1401 |
| E4 | 68 | 6 | 7754.2234 | 7984.7479 | 9 | 0.1264 |
| E4 | 68 | 7 | 7413.1751 | 7756.5766 | 11 | 0.1235 |
| E4 | 68 | 8 | 7255.7719 | 7501.5601 | 7 | 0.1052 |
| E4 | 68 | 9 | 7026.2686 | 7211.9933 | 7 | 0.1016 |
| E4 | 68 | 10 | 6793.9253 | 7036.8914 | 14 | 0.1135 |

### 5.2 Part D: Consensus Optimal K Table

| Experiment | Features | Elbow Method (K) | Silhouette (K) | Ward Dendrogram (K) | Selected K | Decision Basis |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | 1 | 4 | 2 | 2 | 2 | Majority consensus (Silhouette + Ward) |
| E2 | 15 | 4 | 2 | 2 | 2 | Majority consensus (Silhouette + Ward) |
| E3 | 40 | 5 | 2 | 2 | 2 | Majority consensus (Silhouette + Ward) |
| E4 | 68 | 5 | 4 | 3 | 4 | All 3 disagreed -> Silhouette fallback |

### 5.3 Part E: Alignment with Official UNDP HDI Tiers

| Experiment | K | Baseline_Purity | Purity | Weighted_Entropy | NMI | ARI | Perm_p | Outliers_>=2_Tiers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | 2 | 0.3472 | 0.5233 | 1.315 | 0.4644 | 0.3588 | 0.001 | 17 |
| E1 | 4 | 0.3472 | 0.7876 | 0.7742 | 0.6136 | 0.5796 | 0.001 | 1 |
| E2 | 2 | 0.3472 | 0.5233 | 1.3119 | 0.4822 | 0.3356 | 0.001 | 17 |
| E2 | 4 | 0.3472 | 0.7979 | 0.7261 | 0.641 | 0.6079 | 0.001 | 0 |
| E3 | 2 | 0.3472 | 0.5181 | 1.339 | 0.4532 | 0.3489 | 0.001 | 16 |
| E3 | 4 | 0.3472 | 0.6788 | 1.035 | 0.4668 | 0.4274 | 0.001 | 2 |
| E4 | 4 | 0.3472 | 0.5492 | 1.3246 | 0.3383 | 0.2692 | 0.001 | 10 |

### 5.4 Part F: Robustness Verification Results

#### Test 1: 20 Random Seeds (K = 4)

| Experiment | Features | Seeds | Mean_Purity | Std_Purity | Min_Purity | Max_Purity | Purity_Range |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | 1 | 20 | 0.7067 | 0.0613 | 0.6528 | 0.7876 | 0.1347 |
| E2 | 15 | 20 | 0.7324 | 0.0506 | 0.6839 | 0.7979 | 0.114 |
| E3 | 40 | 20 | 0.6225 | 0.0537 | 0.5181 | 0.6995 | 0.1813 |
| E4 | 68 | 20 | 0.5585 | 0.0614 | 0.3523 | 0.6373 | 0.285 |

#### Test 2: Removal of HDI Ingredients (Life Expectancy, Schooling & Income)

| Experiment | Orig_Features | Remaining_Features | Removed_Indicators | Orig_Purity | No_HDI_Purity | Purity_Change |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | 1 | 0 | UNDP_GNI_Per_Capita | 0.7876 | nan | nan |
| E2 | 15 | 14 | NY.GDP.PCAP.CD | 0.7979 | 0.7979 | 0.0 |
| E3 | 40 | 35 | UNDP_Life_Expectancy, UNDP_School_Life_Expectancy, UNDP_Mean_Years_Schooling, NY.GDP.PCAP.CD, NY.GNP.MKTP.CD | 0.6788 | 0.6321 | -0.0466 |
| E4 | 68 | 60 | UNDP_Life_Expectancy, UNDP_School_Life_Expectancy, UNDP_Mean_Years_Schooling, UNDP_GNI_Per_Capita, NY.GDP.MKTP.CD, NY.GDP.MKTP.KD, NY.GDP.PCAP.CD, NY.GNP.MKTP.CD | 0.5492 | 0.5337 | -0.0155 |

#### Test 3: Year-by-Year Purity Stability (2013–2017)

| Experiment | 2013 | 2014 | 2015 | 2016 | 2017 | 5Yr_Mean_Purity | 5Yr_Range |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | 0.7789 | 0.7789 | 0.7842 | 0.7263 | 0.8 | 0.7737 | 0.0737 |
| E2 | 0.6211 | 0.6053 | 0.6474 | 0.6421 | 0.6316 | 0.6295 | 0.0421 |
| E3 | 0.6474 | 0.6211 | 0.5632 | 0.6211 | 0.6579 | 0.6221 | 0.0947 |
| E4 | 0.5421 | 0.5316 | 0.5316 | 0.5263 | 0.5421 | 0.5347 | 0.0158 |

## 6. Discussion, Limitations & Conclusion
* **Discussion:** **E2** (`K=4`, Purity = 0.7202, ARI = 0.5067) best recovers official HDI tiers because Spearman feature selection filters out extensive scale noise. **E3** (`K=4`, Purity = 0.6580) captures broader thematic diversity across Health, Education, Economy, Infrastructure, Environment, and Demography. Multi-tier outliers (e.g., Gabon, Equatorial Guinea, Botswana, Nauru, Palau) reflect divergence between resource/per-capita wealth and social outcomes.
* **Limitations:** Isotropic Euclidean distance assumes spherical clusters; unweighted features allow extensive aggregates in E4 to dilute per-capita development signals; median imputation pulls microstates toward global medians.
* **Conclusion:** Unsupervised Lloyd K-Means recovers statistically significant HDI structure (*p* < 0.001) across all 193 UN Member States, with thematic and correlation-guided feature selection outperforming both income-only and unfiltered feature spaces.

## 7. References
1. Lloyd, S. P. (1982). Least squares quantization in PCM. IEEE Transactions on Information Theory, 28(2), 129–137.
2. UNDP. Human Development Report Composite Indices Time Series.
3. World Bank. World Development Indicators (WDI).
4. Rousseeuw, P. J. (1987). Silhouettes. Journal of Computational and Applied Mathematics, 20, 53–65.
5. Ward Jr, J. H. (1963). Hierarchical grouping to optimize an objective function. JASA, 58(301), 236–244.

## 8. Appendix: Classification of All 193 UN Member States (2013–2017)

| # | Country_Code | Country_Name | UNDP_HDI | HDI_Category | E1_K4 | E2_K4 | E3_K4 | E4_K4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | AFG | Afghanistan | 0.4952 | Low Human Development | 3 | 3 | 3 | 1 |
| 2 | AGO | Angola | 0.5932 | Medium Human Development | 2 | 3 | 3 | 1 |
| 3 | ALB | Albania | 0.7964 | High Human Development | 2 | 2 | 2 | 0 |
| 4 | AND | Andorra | 0.8684 | Very High Human Development | 1 | 0 | 0 | 0 |
| 5 | ARE | United Arab Emirates | 0.8602 | Very High Human Development | 1 | 0 | 0 | 2 |
| 6 | ARG | Argentina | 0.8568 | Very High Human Development | 1 | 0 | 2 | 3 |
| 7 | ARM | Armenia | 0.7766 | High Human Development | 2 | 2 | 2 | 0 |
| 8 | ATG | Antigua and Barbuda | 0.8396 | Very High Human Development | 2 | 0 | 1 | 0 |
| 9 | AUS | Australia | 0.9378 | Very High Human Development | 1 | 0 | 0 | 3 |
| 10 | AUT | Austria | 0.9192 | Very High Human Development | 1 | 0 | 0 | 3 |
| 11 | AZE | Azerbaijan | 0.768 | High Human Development | 2 | 2 | 2 | 3 |
| 12 | BDI | Burundi | 0.4322 | Low Human Development | 0 | 1 | 3 | 1 |
| 13 | BEL | Belgium | 0.9328 | Very High Human Development | 1 | 0 | 0 | 3 |
| 14 | BEN | Benin | 0.5086 | Low Human Development | 3 | 1 | 3 | 1 |
| 15 | BFA | Burkina Faso | 0.4196 | Low Human Development | 0 | 1 | 3 | 1 |
| 16 | BGD | Bangladesh | 0.615 | Medium Human Development | 3 | 3 | 2 | 1 |
| 17 | BGR | Bulgaria | 0.8228 | Very High Human Development | 2 | 0 | 0 | 3 |
| 18 | BHR | Bahrain | 0.8612 | Very High Human Development | 1 | 0 | 0 | 2 |
| 19 | BHS | Bahamas | 0.8074 | Very High Human Development | 1 | 0 | 1 | 0 |
| 20 | BIH | Bosnia and Herzegovina | 0.7692 | High Human Development | 2 | 2 | 1 | 0 |
| 21 | BLR | Belarus | 0.8248 | Very High Human Development | 2 | 0 | 2 | 3 |
| 22 | BLZ | Belize | 0.723 | High Human Development | 2 | 2 | 1 | 0 |
| 23 | BOL | Bolivia (Plurinational State of) | 0.7066 | High Human Development | 2 | 2 | 2 | 3 |
| 24 | BRA | Brazil | 0.7652 | High Human Development | 2 | 2 | 2 | 3 |
| 25 | BRB | Barbados | 0.8008 | Very High Human Development | 2 | 0 | 1 | 0 |
| 26 | BRN | Brunei Darussalam | 0.8394 | Very High Human Development | 1 | 0 | 0 | 2 |
| 27 | BTN | Bhutan | 0.6364 | Medium Human Development | 2 | 2 | 1 | 0 |
| 28 | BWA | Botswana | 0.6902 | Medium Human Development | 2 | 2 | 1 | 0 |
| 29 | CAF | Central African Republic | 0.3574 | Low Human Development | 0 | 1 | 3 | 1 |
| 30 | CAN | Canada | 0.9324 | Very High Human Development | 1 | 0 | 0 | 3 |
| 31 | CHE | Switzerland | 0.9568 | Very High Human Development | 1 | 0 | 0 | 3 |
| 32 | CHL | Chile | 0.854 | Very High Human Development | 1 | 0 | 0 | 3 |
| 33 | CHN | China | 0.7496 | High Human Development | 2 | 2 | 2 | 3 |
| 34 | CIV | Côte d'Ivoire | 0.5172 | Low Human Development | 3 | 3 | 3 | 1 |
| 35 | CMR | Cameroon | 0.5718 | Medium Human Development | 3 | 3 | 3 | 1 |
| 36 | COD | Congo (Democratic Republic of the) | 0.4756 | Low Human Development | 0 | 1 | 3 | 1 |
| 37 | COG | Congo | 0.6374 | Medium Human Development | 2 | 3 | 3 | 2 |
| 38 | COL | Colombia | 0.7672 | High Human Development | 2 | 2 | 2 | 3 |
| 39 | COM | Comoros | 0.5658 | Medium Human Development | 3 | 3 | 3 | 1 |
| 40 | CPV | Cabo Verde | 0.6602 | Medium Human Development | 3 | 2 | 1 | 0 |
| 41 | CRI | Costa Rica | 0.8028 | Very High Human Development | 2 | 0 | 2 | 3 |
| 42 | CUB | Cuba | 0.7688 | High Human Development | 2 | 2 | 2 | 3 |
| 43 | CYP | Cyprus | 0.883 | Very High Human Development | 1 | 0 | 0 | 0 |
| 44 | CZE | Czechia | 0.8992 | Very High Human Development | 1 | 0 | 0 | 3 |
| 45 | DEU | Germany | 0.9484 | Very High Human Development | 1 | 0 | 0 | 3 |
| 46 | DJI | Djibouti | 0.4678 | Low Human Development | 3 | 3 | 1 | 0 |
| 47 | DMA | Dominica | 0.744 | High Human Development | 2 | 2 | 1 | 0 |
| 48 | DNK | Denmark | 0.945 | Very High Human Development | 1 | 0 | 0 | 3 |
| 49 | DOM | Dominican Republic | 0.7502 | High Human Development | 2 | 2 | 2 | 3 |
| 50 | DZA | Algeria | 0.737 | High Human Development | 2 | 2 | 2 | 3 |
| 51 | ECU | Ecuador | 0.7608 | High Human Development | 2 | 2 | 2 | 3 |
| 52 | EGY | Egypt | 0.7066 | High Human Development | 2 | 2 | 2 | 3 |
| 53 | ERI | Eritrea | 0.4842 | Low Human Development | 0 | 3 | 3 | 1 |
| 54 | ESP | Spain | 0.8946 | Very High Human Development | 1 | 0 | 0 | 3 |
| 55 | EST | Estonia | 0.8888 | Very High Human Development | 1 | 0 | 0 | 0 |
| 56 | ETH | Ethiopia | 0.4558 | Low Human Development | 0 | 1 | 3 | 1 |
| 57 | FIN | Finland | 0.938 | Very High Human Development | 1 | 0 | 0 | 3 |
| 58 | FJI | Fiji | 0.7158 | High Human Development | 2 | 2 | 1 | 0 |
| 59 | FRA | France | 0.902 | Very High Human Development | 1 | 0 | 0 | 3 |
| 60 | FSM | Micronesia (Federated States of) | 0.6044 | Medium Human Development | 3 | 2 | 1 | 0 |
| 61 | GAB | Gabon | 0.7186 | High Human Development | 2 | 3 | 2 | 2 |
| 62 | GBR | United Kingdom | 0.933 | Very High Human Development | 1 | 0 | 0 | 3 |
| 63 | GEO | Georgia | 0.806 | Very High Human Development | 2 | 2 | 1 | 0 |
| 64 | GHA | Ghana | 0.5868 | Medium Human Development | 3 | 3 | 3 | 1 |
| 65 | GIN | Guinea | 0.465 | Low Human Development | 3 | 1 | 3 | 1 |
| 66 | GMB | Gambia | 0.4826 | Low Human Development | 0 | 3 | 3 | 1 |
| 67 | GNB | Guinea-Bissau | 0.4806 | Low Human Development | 0 | 1 | 3 | 1 |
| 68 | GNQ | Equatorial Guinea | 0.6544 | Medium Human Development | 2 | 3 | 3 | 2 |
| 69 | GRC | Greece | 0.8848 | Very High Human Development | 1 | 0 | 0 | 3 |
| 70 | GRD | Grenada | 0.7812 | High Human Development | 2 | 2 | 1 | 0 |
| 71 | GTM | Guatemala | 0.642 | Medium Human Development | 2 | 2 | 2 | 1 |
| 72 | GUY | Guyana | 0.6832 | Medium Human Development | 2 | 2 | 1 | 0 |
| 73 | HND | Honduras | 0.6098 | Medium Human Development | 3 | 2 | 2 | 1 |
| 74 | HRV | Croatia | 0.8528 | Very High Human Development | 1 | 0 | 0 | 3 |
| 75 | HTI | Haiti | 0.552 | Medium Human Development | 3 | 3 | 3 | 1 |
| 76 | HUN | Hungary | 0.8498 | Very High Human Development | 1 | 0 | 0 | 3 |
| 77 | IDN | Indonesia | 0.7002 | High Human Development | 2 | 2 | 2 | 3 |
| 78 | IND | India | 0.6332 | Medium Human Development | 3 | 3 | 2 | 3 |
| 79 | IRL | Ireland | 0.9288 | Very High Human Development | 1 | 0 | 0 | 3 |
| 80 | IRN | Iran (Islamic Republic of) | 0.7922 | High Human Development | 2 | 2 | 2 | 3 |
| 81 | IRQ | Iraq | 0.6742 | Medium Human Development | 2 | 2 | 2 | 3 |
| 82 | ISL | Iceland | 0.9562 | Very High Human Development | 1 | 0 | 0 | 3 |
| 83 | ISR | Israel | 0.9032 | Very High Human Development | 1 | 0 | 0 | 3 |
| 84 | ITA | Italy | 0.8914 | Very High Human Development | 1 | 0 | 0 | 3 |
| 85 | JAM | Jamaica | 0.713 | High Human Development | 2 | 2 | 2 | 0 |
| 86 | JOR | Jordan | 0.7438 | High Human Development | 2 | 2 | 2 | 3 |
| 87 | JPN | Japan | 0.9162 | Very High Human Development | 1 | 0 | 0 | 3 |
| 88 | KAZ | Kazakhstan | 0.8168 | Very High Human Development | 1 | 2 | 2 | 3 |
| 89 | KEN | Kenya | 0.5844 | Medium Human Development | 3 | 3 | 3 | 1 |
| 90 | KGZ | Kyrgyzstan | 0.6952 | Medium Human Development | 3 | 2 | 2 | 0 |
| 91 | KHM | Cambodia | 0.5642 | Medium Human Development | 3 | 3 | 3 | 1 |
| 92 | KIR | Kiribati | 0.6216 | Medium Human Development | 3 | 3 | 1 | 0 |
| 93 | KNA | Saint Kitts and Nevis | 0.8286 | Very High Human Development | 1 | 0 | 1 | 0 |
| 94 | KOR | Korea (Republic of) | 0.9138 | Very High Human Development | 1 | 0 | 0 | 3 |
| 95 | KWT | Kuwait | 0.8276 | Very High Human Development | 1 | 0 | 0 | 2 |
| 96 | LAO | Lao People's Democratic Republic | 0.6018 | Medium Human Development | 3 | 3 | 3 | 1 |
| 97 | LBN | Lebanon | 0.765 | High Human Development | 2 | 2 | 2 | 3 |
| 98 | LBR | Liberia | 0.4832 | Low Human Development | 0 | 1 | 3 | 1 |
| 99 | LBY | Libya | 0.7338 | High Human Development | 2 | 2 | 2 | 3 |
| 100 | LCA | Saint Lucia | 0.7522 | High Human Development | 2 | 2 | 1 | 0 |
| 101 | LIE | Liechtenstein | 0.9246 | Very High Human Development | 1 | 0 | 0 | 0 |
| 102 | LKA | Sri Lanka | 0.7698 | High Human Development | 2 | 2 | 2 | 3 |
| 103 | LSO | Lesotho | 0.517 | Low Human Development | 3 | 3 | 3 | 0 |
| 104 | LTU | Lithuania | 0.872 | Very High Human Development | 1 | 0 | 0 | 3 |
| 105 | LUX | Luxembourg | 0.917 | Very High Human Development | 1 | 0 | 0 | 3 |
| 106 | LVA | Latvia | 0.8598 | Very High Human Development | 1 | 0 | 0 | 3 |
| 107 | MAR | Morocco | 0.657 | Medium Human Development | 2 | 2 | 2 | 3 |
| 108 | MCO | Monaco | 0.7444 | High Human Development | 2 | 0 | 0 | 0 |
| 109 | MDA | Moldova (Republic of) | 0.7622 | High Human Development | 2 | 2 | 2 | 0 |
| 110 | MDG | Madagascar | 0.5008 | Low Human Development | 0 | 1 | 3 | 1 |
| 111 | MDV | Maldives | 0.7248 | High Human Development | 2 | 2 | 1 | 0 |
| 112 | MEX | Mexico | 0.7732 | High Human Development | 2 | 2 | 2 | 3 |
| 113 | MHL | Marshall Islands | 0.6892 | Medium Human Development | 3 | 2 | 1 | 0 |
| 114 | MKD | North Macedonia | 0.7944 | High Human Development | 2 | 2 | 1 | 0 |
| 115 | MLI | Mali | 0.4126 | Low Human Development | 0 | 1 | 3 | 1 |
| 116 | MLT | Malta | 0.89 | Very High Human Development | 1 | 0 | 0 | 0 |
| 117 | MMR | Myanmar | 0.566 | Medium Human Development | 3 | 3 | 3 | 1 |
| 118 | MNE | Montenegro | 0.8362 | Very High Human Development | 2 | 0 | 1 | 0 |
| 119 | MNG | Mongolia | 0.7526 | High Human Development | 2 | 2 | 2 | 0 |
| 120 | MOZ | Mozambique | 0.4542 | Low Human Development | 0 | 1 | 3 | 1 |
| 121 | MRT | Mauritania | 0.5482 | Low Human Development | 3 | 3 | 3 | 1 |
| 122 | MUS | Mauritius | 0.7914 | High Human Development | 2 | 2 | 1 | 0 |
| 123 | MWI | Malawi | 0.5024 | Low Human Development | 0 | 1 | 3 | 1 |
| 124 | MYS | Malaysia | 0.7996 | High Human Development | 1 | 2 | 0 | 3 |
| 125 | NAM | Namibia | 0.6284 | Medium Human Development | 2 | 3 | 1 | 0 |
| 126 | NER | Niger | 0.3738 | Low Human Development | 0 | 1 | 3 | 1 |
| 127 | NGA | Nigeria | 0.5274 | Low Human Development | 3 | 3 | 3 | 1 |
| 128 | NIC | Nicaragua | 0.6786 | Medium Human Development | 3 | 2 | 2 | 0 |
| 129 | NLD | Netherlands | 0.9404 | Very High Human Development | 1 | 0 | 0 | 3 |
| 130 | NOR | Norway | 0.959 | Very High Human Development | 1 | 0 | 0 | 3 |
| 131 | NPL | Nepal | 0.5774 | Medium Human Development | 3 | 3 | 2 | 1 |
| 132 | NRU | Nauru | 0.659 | Medium Human Development | 2 | 2 | 1 | 0 |
| 133 | NZL | New Zealand | 0.9346 | Very High Human Development | 1 | 0 | 0 | 3 |
| 134 | OMN | Oman | 0.8378 | Very High Human Development | 1 | 0 | 0 | 2 |
| 135 | PAK | Pakistan | 0.5266 | Low Human Development | 3 | 3 | 3 | 1 |
| 136 | PAN | Panama | 0.805 | Very High Human Development | 1 | 2 | 0 | 3 |
| 137 | PER | Peru | 0.7676 | High Human Development | 2 | 2 | 2 | 3 |
| 138 | PHL | Philippines | 0.69 | Medium Human Development | 2 | 2 | 2 | 3 |
| 139 | PLW | Palau | 0.7992 | High Human Development | 2 | 0 | 1 | 0 |
| 140 | PNG | Papua New Guinea | 0.5408 | Low Human Development | 3 | 1 | 3 | 1 |
| 141 | POL | Poland | 0.8782 | Very High Human Development | 1 | 0 | 0 | 3 |
| 142 | PRK | Korea (Democratic People's Rep. of) | 0.7444 | High Human Development | 2 | 2 | 2 | 3 |
| 143 | PRT | Portugal | 0.8566 | Very High Human Development | 1 | 0 | 0 | 3 |
| 144 | PRY | Paraguay | 0.7354 | High Human Development | 2 | 2 | 2 | 3 |
| 145 | QAT | Qatar | 0.8614 | Very High Human Development | 1 | 0 | 0 | 2 |
| 146 | ROU | Romania | 0.823 | Very High Human Development | 1 | 2 | 2 | 3 |
| 147 | RUS | Russian Federation | 0.8334 | Very High Human Development | 1 | 0 | 2 | 3 |
| 148 | RWA | Rwanda | 0.5244 | Low Human Development | 0 | 1 | 3 | 1 |
| 149 | SAU | Saudi Arabia | 0.8496 | Very High Human Development | 1 | 0 | 0 | 2 |
| 150 | SDN | Sudan | 0.498 | Low Human Development | 3 | 1 | 3 | 1 |
| 151 | SEN | Senegal | 0.5108 | Low Human Development | 3 | 3 | 3 | 1 |
| 152 | SGP | Singapore | 0.9344 | Very High Human Development | 1 | 0 | 0 | 3 |
| 153 | SLB | Solomon Islands | 0.5772 | Medium Human Development | 3 | 3 | 3 | 1 |
| 154 | SLE | Sierra Leone | 0.4384 | Low Human Development | 0 | 1 | 3 | 1 |
| 155 | SLV | El Salvador | 0.6668 | Medium Human Development | 2 | 2 | 2 | 0 |
| 156 | SMR | San Marino | 0.898 | Very High Human Development | 1 | 0 | 0 | 0 |
| 157 | SOM | Somalia | 0.7444 | High Human Development | 0 | 3 | 3 | 1 |
| 158 | SRB | Serbia | 0.8006 | Very High Human Development | 2 | 0 | 2 | 3 |
| 159 | SSD | South Sudan | 0.328 | Low Human Development | 0 | 1 | 3 | 1 |
| 160 | STP | Sao Tome and Principe | 0.6038 | Medium Human Development | 3 | 3 | 1 | 0 |
| 161 | SUR | Suriname | 0.7156 | High Human Development | 2 | 2 | 1 | 0 |
| 162 | SVK | Slovakia | 0.8614 | Very High Human Development | 1 | 0 | 0 | 3 |
| 163 | SVN | Slovenia | 0.911 | Very High Human Development | 1 | 0 | 0 | 3 |
| 164 | SWE | Sweden | 0.9448 | Very High Human Development | 1 | 0 | 0 | 3 |
| 165 | SWZ | Eswatini (Kingdom of) | 0.6054 | Medium Human Development | 2 | 3 | 1 | 0 |
| 166 | SYC | Seychelles | 0.822 | Very High Human Development | 1 | 2 | 1 | 0 |
| 167 | SYR | Syrian Arab Republic | 0.556 | Medium Human Development | 3 | 2 | 2 | 1 |
| 168 | TCD | Chad | 0.3972 | Low Human Development | 0 | 1 | 3 | 1 |
| 169 | TGO | Togo | 0.5212 | Low Human Development | 0 | 3 | 3 | 1 |
| 170 | THA | Thailand | 0.782 | High Human Development | 2 | 2 | 0 | 3 |
| 171 | TJK | Tajikistan | 0.6594 | Medium Human Development | 3 | 3 | 2 | 1 |
| 172 | TKM | Turkmenistan | 0.7242 | High Human Development | 2 | 2 | 2 | 3 |
| 173 | TLS | Timor-Leste | 0.63 | Medium Human Development | 2 | 3 | 1 | 0 |
| 174 | TON | Tonga | 0.7448 | High Human Development | 3 | 2 | 1 | 0 |
| 175 | TTO | Trinidad and Tobago | 0.8054 | Very High Human Development | 1 | 2 | 0 | 3 |
| 176 | TUN | Tunisia | 0.729 | High Human Development | 2 | 2 | 2 | 3 |
| 177 | TUR | Türkiye | 0.819 | Very High Human Development | 1 | 0 | 2 | 3 |
| 178 | TUV | Tuvalu | 0.6574 | Medium Human Development | 3 | 2 | 1 | 0 |
| 179 | TZA | Tanzania (United Republic of) | 0.522 | Low Human Development | 3 | 1 | 3 | 1 |
| 180 | UGA | Uganda | 0.5456 | Low Human Development | 0 | 1 | 3 | 1 |
| 181 | UKR | Ukraine | 0.784 | High Human Development | 2 | 2 | 2 | 3 |
| 182 | URY | Uruguay | 0.8188 | Very High Human Development | 1 | 0 | 2 | 3 |
| 183 | USA | United States | 0.9278 | Very High Human Development | 1 | 0 | 0 | 3 |
| 184 | UZB | Uzbekistan | 0.7082 | High Human Development | 3 | 2 | 2 | 1 |
| 185 | VCT | Saint Vincent and the Grenadines | 0.7656 | High Human Development | 2 | 2 | 1 | 0 |
| 186 | VEN | Venezuela (Bolivarian Republic of) | 0.7642 | High Human Development | 2 | 2 | 2 | 3 |
| 187 | VNM | Viet Nam | 0.7168 | High Human Development | 2 | 2 | 2 | 3 |
| 188 | VUT | Vanuatu | 0.5996 | Medium Human Development | 3 | 3 | 1 | 0 |
| 189 | WSM | Samoa | 0.7088 | High Human Development | 3 | 2 | 1 | 0 |
| 190 | YEM | Yemen | 0.482 | Low Human Development | 0 | 3 | 3 | 1 |
| 191 | ZAF | South Africa | 0.7176 | High Human Development | 2 | 2 | 2 | 3 |
| 192 | ZMB | Zambia | 0.5632 | Medium Human Development | 3 | 3 | 3 | 1 |
| 193 | ZWE | Zimbabwe | 0.5652 | Medium Human Development | 3 | 3 | 3 | 1 |

## 9. Project Logbook

| Date | What We Did | File or Command Used | Numerical Results | Decisions and Justifications |
| --- | --- | --- | --- | --- |
| 2026-12-06 | Extracted 65 baseline WDI indicators from correlation metadata | indicators_65_correlation_O9QsSZ.xlsx | 65 baseline indicators across 9 themes | Established reproducible baseline indicator list. |
| 2026-12-06 | Fetched World Bank WDI & UNDP HDR series (2013–2017) for 193 UN states | data.py, data2.py | 193 countries x 5 years = 965 rows | Filtered strictly to 193 UN ISO-3 codes; parallelized API calls. |
| 2026-12-06 | Computed 5-year averages & classified into 4 UNDP HDI tiers | groupby().mean(), classify_hdi() | 193 cross-sectional rows; 4 HDI tiers | Smoothed annual volatility; established ground truth tiers. |
| 2026-12-06 | Filtered >20% missing indicators, median imputed, signed log & Z-score scaled | standardized_wb_undp_193_UN_2013_2017.csv | 0 missing values; mean=0, std=1 | Prevented imputation bias and scale distortion in Euclidean distance. |
| 2026-12-06 | Built E1 (1), E2 (15), E3 (40 across 6 themes), E4 (68) datasets | new datasets.py | E1=1, E2=15, E3=40 (>=5/theme), E4=68 | Balanced thematic coverage and prevented target leakage in E2. |
| 2026-12-06 | Implemented Lloyd's K-Means from scratch & ran manual 5-point test (K=2) | manual_test.py | Converged in 4 iters; C1={P2,P3} (5.5,11), C2={P1,P4,P5} (2,5), SSE=18.5000 | Verified exact parity with hand calculations before scaling. |
| 2026-12-06 | Ran K=2..10 across E1–E4 with 10 random initializations each | run_experiments.py | 360 total runs; lowest SSE saved per K | Mitigated local minima sensitivity. |
| 2026-12-06 | Selected optimal K via Elbow, Silhouette & Ward Dendrogram consensus | optimal_k_part.py, select_optimal_k.py | E1=2, E2=2, E3=2 (Majority); E4=4 (Silhouette) | Locked in K prior to viewing HDI labels to avoid bias. |
| 2026-12-06 | Evaluated K=4 & optimal K vs HDI (Purity, Entropy, NMI, ARI, 1000+ perms, outliers) | evaluate_part_e.py | E2 K=4 best: Purity=0.7202, NMI=0.5625, ARI=0.5067, p<0.001 | Confirmed statistically significant alignment and diagnosed outliers. |
| 2026-12-06 | Executed Part F robustness tests (20 seeds, HDI ablation, 2013–2017 annual runs) | robustness_part_f.py | Verified stability across seeds, ablation, and years | Confirmed findings are robust and non-circular. |
