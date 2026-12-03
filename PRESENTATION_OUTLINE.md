# Presentation & Demonstration Outline (10 Slides + Live Demo)

## Slide 1: Title & Instructor Scope
* **Topic:** Unsupervised Sentiment Analysis of Ethiopian Social Media Comments on **Ethio Telecom (telebirr)**
* **Algorithms:** K-Means, K-Medoids (`KMedoidsPAM`), Agglomerative Hierarchical Clustering ($k = 3$)
* **Strict Scope Compliance:** Single Ethiopian institution (**Ethio Telecom / telebirr**), excluding comments about video content, tutorials, promotions, giveaways, or unrelated events.

## Slide 2: Dataset Collection & Relevance Audit
* **12,510 Raw → 5,404 Audited Relevant Comments** (`2021-05` to `2026-12`):
  * **Google Play (`cn.tydic.ethiopay`):** 8,874 raw → 4,770 cleaned
  * **YouTube (`@telebirr_et`, `@Ethio_telecom`, telebirr discussions):** 3,410 raw → 410 cleaned (after removing 1,468 content/giveaway/non-evaluative comments + 128 agent replies)
  * **Apple App Store (`telebirr`, `telebirr Remit`, `telebirr partner`):** 226 raw → 224 cleaned
* *Visual:* `outputs/figures/eda_platform_language.png`

## Slide 3: Multilingual Preprocessing & Hybrid Feature Space
* **Languages:** English (4,616), Amharic Ge'ez (496), Other/Unclassified (169), Amharic Transliterated (50), Afaan Oromoo (39), Mixed (34).
* **Normalization:** NFKC, curly-apostrophe fix (`doesn’t` → `does not`), Ethiopic punctuation cleanup, Fidel homophone unification, Snowball stemming, negation preservation.
* **Explicit Hybrid Feature Representation (`X_comb`):**
  * **TF-IDF** (unigrams + bigrams) + **LSA** (`TruncatedSVD`, 20D, weight `0.35`) + **Handcrafted Sentiment/Negation/Inquiry Indicators** (6D, weight `0.65`), L2-normalized.
  * *Ablation:* Pure TF-IDF + LSA clusters by language (`Sil = 0.0557`); Hybrid representation clusters by sentiment (`Sil = 0.4332`).

## Slide 4: Clustering Algorithms ($k = 3$)
1. **K-Means:** Centroid-based ($O(Nkd)$, `0.060s`)
2. **K-Medoids (`KMedoidsPAM`):** Multi-start Voronoi + exact PAM 1-swap refinement using real comment medoids (`2.765s`)
3. **Agglomerative (Ward):** Full-corpus hierarchical linkage (`0.878s`) + Dendrogram

## Slide 5: Cluster Interpretation & Medoids
* **Positive (43.9%–50.1%):** `good, best, nice, thank, easi, fast, love, በጣም`
  * *K-Medoids Medoid:* `"Galatoomi atiis😘"`
* **Negative (30.8%–40.0%):** `not work, updat, cannot, open, fix, problem, crash`
  * *K-Medoids Medoid:* `"In my opinion, Telebirr lacks a lot of things... once the information is filled in by itself, it cannot be edited..."`
* **Neutral / Mixed (16.2%–19.1%):** `use, በጣም, interest, new, servic, updat`
* *Visuals:* `outputs/figures/cluster_wordclouds.png`, `outputs/figures/clustering_pca_tsne.png`, `outputs/figures/hierarchical_dendrogram.png`

## Slide 6: Insights Across Platforms, Time & Service Topics
* **Platforms:** Apple App Store **76.8% Negative** (iOS crashes/Face ID); Google Play **49.8% Positive**; evaluative YouTube **55.4% Positive**.
* **Time Trend:** Negative share dropped from **67.9% (2021) / 69.8% (2023)** to **18.3%–26.6% (2025–2026)**.
* **Pain Points:** App Updates (**79.8% Neg**), Fayda KYC (**78.4% Neg**), Login/OTP/WiFi (**65.9% Neg**).
* *Visuals:* `outputs/figures/sentiment_by_platform.png`, `outputs/figures/sentiment_by_year_and_topic.png`

## Slide 7: Evaluation Comparison (Internal & 200-Sample Reference)
* **K-Means:** Highest Silhouette (`0.4332`), Calinski–Harabasz (`3,555.75`), fastest (`0.060s`), `ARI = 0.5395`, `NMI = 0.4197`, `Acc = 77.5%`.
* **K-Medoids:** Best Davies–Bouldin (`0.9700`), tied `ARI = 0.5395`, `Acc = 77.5%`, real medoid prototypes (`2.765s`).
* **Agglomerative:** Highest Negative recall (`90.3%`), full dendrogram (`0.878s`), `ARI = 0.4549`, `Acc = 76.0%`.
* *Visuals:* `outputs/figures/algorithm_internal_metrics.png`, `outputs/figures/validation_confusion_matrices.png`

## Slide 8: Limitations & Error Analysis
* Real cases from `outputs/tables/validation_mismatches.csv`:
  * **Sarcasm:** `"phenomenal... mere 21% service charge"`
  * **Mixed Sentiment:** `"best mobile apps, but transaction fees are nothing short of robbery"`
  * **Code-Switching / Unspaced Amharic:** `"Kaxam meqe ap"`, `"ጥሩመተግበርያነው"`
  * **Context-Dependent Objections:** `"way use only mobile data"`, Islamic `Riba` interest objection

## Slide 9: Actionable Recommendations for Ethio Telecom (telebirr)
1. Enable WiFi / fallback OTP login without requiring active SIM mobile data balance.
2. Strengthen iOS release QA (launch blinking, Face ID, iOS version compatibility).
3. Simplify Fayda Digital ID phone-number mismatch recovery and expose clear in-app troubleshooting.

## Slide 10: Live Demonstration Walkthrough
1. Open [telebirr_sentiment_clustering.ipynb](file:///home/yilu/Documents/ML_Group/telebirr_sentiment_clustering.ipynb) in Jupyter.
2. Show raw (`12,510`) vs. audited (`5,404`) filtering summary and language breakdown.
3. Walk through K-Means, K-Medoids (`KMedoidsPAM`), and Agglomerative Dendrogram outputs, confusion matrices, and error examples.
