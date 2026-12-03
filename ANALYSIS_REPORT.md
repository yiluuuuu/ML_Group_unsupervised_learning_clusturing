# Technical Analysis Report: Unsupervised Sentiment Analysis of Ethio Telecom (telebirr) Comments

**Course:** Machine Learning — Assignment 2 | **Instructor:** Dr. Fantahun  
**Group Members:** 1. Yilkal Bewuketu, 2. Yonatan Alebachew, 3. Zelalem Mengistu, 4. Worku Mengesah

## 1. Executive Summary
This project implements and evaluates an unsupervised sentiment analysis pipeline on **5,404 audited real-world comments** (retained from **12,510 raw comments**) that directly evaluate **Ethio Telecom's telebirr** services across **Google Play Store** (`4,770`), **YouTube** (`410`), and **Apple App Store** (`224`). We implement and compare three clustering algorithms—**K-Means**, **K-Medoids (Voronoi + FastPAM1 swap refinement)**, and **Agglomerative Hierarchical Clustering (Ward linkage)**—configured for **three sentiment clusters** (*Positive*, *Neutral*, and *Negative*).

A central empirical finding is that **pure lexical TF-IDF + LSA fails to group multilingual Ethiopian comments by sentiment** (Silhouette = `0.0557`, Davies–Bouldin = `3.6944`), because disjoint Ge'ez and Latin scripts cause clusters to form around *language* rather than *polarity*. To overcome this while remaining strictly unsupervised, we construct a unified L2-normalized feature representation combining **TF-IDF**, **LSA (`TruncatedSVD`, 20D)** (`0.35` weight), and **handcrafted multilingual sentiment, negation, and inquiry indicators** (`0.65` weight):
- **K-Means** achieves the highest Silhouette (`0.4332`) and Calinski–Harabasz (`3,555.75`) scores, ties K-Medoids on external alignment (**ARI = `0.5395`**, **NMI = `0.4197`**, **Accuracy = `77.5%`** against 200 audited reference comments), and runs **46× faster** (`0.060s`).
- **K-Medoids (`KMedoidsPAM`)** achieves the best Davies–Bouldin Index (`0.9700`), matches K-Means on external validation (**ARI = `0.5395`**, **NMI = `0.4197`**, **Accuracy = `77.5%`**), and produces actual representative comment medoids (`2.765s`).
- **Agglomerative Hierarchical Clustering (Ward)** achieves **Silhouette = `0.3921`**, **ARI = `0.4549`**, **NMI = `0.3701`**, **Accuracy = `76.0%`** (`0.878s`), delivers the highest **Negative** recall (`90.3%`, catching `56/62` negative comments), and yields a full-corpus dendrogram (`N = 5,404`).

---

## 2. Dataset Audit & Preprocessing Methodology

### 2.1 Single-Institution Relevance Audit
To enforce Dr. Fantahun's single-institution requirement (*comments must evaluate Ethio Telecom / telebirr itself, excluding responses to video content, tutorials, promotions, or unrelated discussions*), [02_preprocess_and_eda.py](file:///home/yilu/Documents/ML_Group/src/02_preprocess_and_eda.py) keeps the raw dataset ([telebirr_raw_combined.csv](file:///home/yilu/Documents/ML_Group/data/raw/telebirr_raw_combined.csv), `12,510` rows) untouched and applies a five-stage audit leaving **5,404 relevant comments**:
1. Removed **128** official Ethio Telecom customer-support replies (`Dear/Daer <name>`, `ውድ/ዉድ ደንበኛችን`, `ሰላም <name>፤`, `^Kb`, `894/127`).
2. Removed **3,904** empty, emoji-only, `< 2`-word fragments, keyboard smashes, PUA/foreign spam, and CV/bio noise.
3. Removed **1,468** YouTube comments responding to video content, tutorials, presenters, channel subscriptions, 10GB giveaways, holiday greetings, unrelated events, or non-evaluative Q&A, retaining **410** evaluative YouTube comments.
4. Removed **369** Google Play / Apple App Store `<= 4`-word person names and non-opinion fragments (`Asnake Ayele Bultumo`, `Abdella Hayder`, etc.).
5. Removed **1,237** normalized duplicates.

![Audited Platform and Language Distribution](file:///home/yilu/Documents/ML_Group/outputs/figures/eda_platform_language.png)
![Audited Yearly Comment Volume](file:///home/yilu/Documents/ML_Group/outputs/figures/eda_yearly_distribution.png)

### 2.2 Multilingual Preprocessing & Hybrid Feature Representation
1. **Unicode & Quote Normalization:** NFKC normalization, zero-width character stripping (`\u200b`–`\u200d`), and curly-apostrophe conversion (`’` → `'`) before contraction expansion (`doesn’t` → `does not`, `can't` → `cannot`).
2. **Language Identification:** Hybrid rule + `langdetect` classifier identifying **English** (`4,616`), **Amharic Ge'ez** (`496`), **Other/Unclassified** (`169`), **Amharic Transliterated** (`50`), **Afaan Oromoo** (`39`), and **Mixed Amharic–English** (`34`).
3. **Language-Specific Normalization & Stemming:** Ethiopic punctuation stripping (`\u1360-\u1368`), Amharic Fidel homophone unification (`ሐ/ኀ/ሃ` → `ሀ`, `ሠ` → `ሰ`, `ዐ/ዓ/ኣ` → `አ`, `ፀ` → `ጸ`), conservative Amharic stemming, English `SnowballStemmer`, and negation-preserving stop-words (`not`, `no`, `never`, `cannot`, `without`, `hin`, `miti`), while excluding `"super"` (from the product name `SuperApp`) from positive bias.
4. **Explicit Feature Representation (`X_comb`):**
   - **TF-IDF:** `TfidfVectorizer(min_df=3, max_df=0.85, ngram_range=(1, 2), sublinear_tf=True, max_features=8000)`
   - **LSA:** `TruncatedSVD(n_components=20)` L2-normalized semantic projection (`0.35` weight)
   - **Handcrafted Sentiment Indicators (6D):** Standardized & L2-normalized ratios of multilingual positive cues, negation-adjusted negative cues, net polarity, inquiry/question cues, polarity presence flag, and exclamation intensity (`0.65` weight).
   - Both components are concatenated and L2-normalized (`X_comb`) so Euclidean distance corresponds monotonically to cosine geometry across all three clustering algorithms.

---

## 3. Clustering Algorithms & Sentiment Identification

### 3.1 Baseline Ablation: Pure TF-IDF + LSA vs. Hybrid Representation
| Representation (K-Means, $k=3$) | Silhouette (↑) | Davies–Bouldin (↓) | Calinski–Harabasz (↑) | Cluster Sizes | Observed Behavior |
|---|---:|---:|---:|---|---|
| Pure TF-IDF + LSA (100D) | 0.0557 | 3.6944 | 217.51 | `[3724, 469, 1211]` | Separates by script/language and frequent lexical hubs |
| **Hybrid TF-IDF + LSA + Handcrafted Cues** | **0.4332** | **0.9896** | **3,555.75** | `[2648, 1022, 1734]` | Separates **Positive**, **Neutral**, and **Negative** across languages |

### 3.2 Cluster Profiles, Top Terms, and Representative Comments
| Algorithm | Positive (%) | Neutral (%) | Negative (%) |
|---|---:|---:|---:|
| **K-Means** | 2,648 (49.00%) | 1,022 (18.91%) | 1,734 (32.09%) |
| **K-Medoids (`KMedoidsPAM`)** | 2,707 (50.09%) | 1,033 (19.12%) | 1,664 (30.79%) |
| **Agglomerative (Ward)** | 2,370 (43.86%) | 875 (16.19%) | 2,159 (39.95%) |

* **Positive Cluster (`good`, `best`, `nice`, `thank`, `easi`, `like`, `fast`, `love`, `amaz`, `great`, `በጣም`):**
  * *K-Medoids Actual Medoid:* `"Galatoomi atiis😘"` (Afaan Oromoo: *"Thank you too"*).
  * *Representative:* `"The app it's very good for all paying a bill, sending money, fuel and airplan ticket, it's the best ."`
* **Negative Cluster (`not`, `work`, `not work`, `updat`, `pleas`, `cannot`, `open`, `fix`, `problem`, `crash`):**
  * *K-Medoids Actual Medoid:* `"In my opinion, Telebirr lacks a lot of things. For example, it does not have a freedom, once the information is filled in by itself, it cannot be edited, and the same goes for the password."`
  * *Representative:* `"It requires mobile sim network only. And is not accessible by other networks (wifi or 2nd sim internet networks)..."`
* **Neutral / Mixed / Ambiguous Cluster (`use`, `በጣም`, `interest`, `new`, `import`, `work`, `servic`, `updat`, `need`):**
  * *K-Medoids Actual Medoid:* `"telebirr bankii Mara of keessatti hammateef Karaa salpaadhaan das dadabarsa malaqa kan mijate"` (Afaan Oromoo description of telebirr multi-bank capabilities).
  * Also captures mixed-tone reviews, service inquiries (`"ቴሌ ብሬ መስራት አቁሟል ምክንያቱን ማወቅ እችላለው"`), and short comments lacking explicit lexicon matches.

### 3.3 Cluster Separation & Visualizations
K-Means inter-cluster centroid Euclidean distances:
- `Positive ↔ Neutral`: **1.4041**
- `Positive ↔ Negative`: **1.3139**
- `Neutral ↔ Negative`: **1.1389**

![PCA and t-SNE Projections](file:///home/yilu/Documents/ML_Group/outputs/figures/clustering_pca_tsne.png)
![Hierarchical Dendrogram](file:///home/yilu/Documents/ML_Group/outputs/figures/hierarchical_dendrogram.png)
![Cluster Word Clouds](file:///home/yilu/Documents/ML_Group/outputs/figures/cluster_wordclouds.png)

---

## 4. Detailed Analysis Across Platforms, Time, and Topics

### 4.1 Platform Distribution (K-Means)
| Platform | Positive | Neutral | Negative | Key Behavioral Pattern |
|---|---:|---:|---:|---|
| **Apple App Store** ($n=224$) | 20.1% | 3.1% | **76.8%** | Dominated by iOS update crashes, blinking/closing on launch, Face ID failure, and diaspora restrictions |
| **Google Play** ($n=4,770$) | **49.8%** | 19.8% | 30.4% | Broad user satisfaction with digital payments alongside WiFi-login and update regressions |
| **YouTube** ($n=410$) | **55.4%** | 17.3% | 27.3% | After removing tutorial/giveaway chatter, evaluative YouTube comments show strong praise (`55.4%`) alongside targeted Fayda/OTP complaints (`27.3%`) |

![Sentiment by Platform](file:///home/yilu/Documents/ML_Group/outputs/figures/sentiment_by_platform.png)

### 4.2 Temporal Evolution (2021–2026) & Service Topics
* **Temporal Shift:** Negative sentiment dominated **2021–2023** (**67.9%**, **60.0%**, **69.8%**) during early launch and SuperApp migration issues, then improved sharply in **2024–2026** (**54.8%**, **60.5%**, **50.1% Positive**; Negative down to **18.3%–26.6%**).
* **Service Topic Breakdown:**
  * **App Performance & Updates:** **79.8% Negative**
  * **Digital ID / Fayda KYC:** **78.4% Negative**
  * **Login, OTP & Connectivity:** **65.9% Negative**
  * **Loan & Credit (Mala / Sanduq):** **35.1% Positive**, **34.3% Negative**, **30.6% Neutral**
  * **Transfers, Payments & Fees:** **54.5% Positive**, **24.7% Negative**, **20.9% Neutral**
  * **General Experience & Praise:** **61.3% Positive**, **21.4% Neutral**, **17.3% Negative**

![Sentiment by Year and Topic](file:///home/yilu/Documents/ML_Group/outputs/figures/sentiment_by_year_and_topic.png)

---

## 5. Algorithm Evaluation and Comparison

External validation used **200 audited reference comments** (`118 Positive`, `62 Negative`, `20 Neutral` in [manual_annotation_sample.csv](file:///home/yilu/Documents/ML_Group/data/processed/manual_annotation_sample.csv)). *Annotation provenance note:* these 200 reference labels were verified directly against original `comment_text` during this audit (assistant-assisted reference verification); [annotation_blind_200.csv](file:///home/yilu/Documents/ML_Group/data/processed/annotation_blind_200.csv) is provided so the student team can record or confirm independent human labels before submission.

| Algorithm | Silhouette (↑) | Davies–Bouldin (↓) | Calinski–Harabasz (↑) | Runtime (s) | ARI (↑) | NMI (↑) | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **K-Means** | **0.4332** | 0.9896 | **3,555.75** | **0.060** | **0.5395** | **0.4197** | **77.5%** | **0.6663** |
| **K-Medoids (`KMedoidsPAM`)** | 0.4318 | **0.9700** | 3,523.30 | 2.765 | **0.5395** | **0.4197** | **77.5%** | **0.6663** |
| **Agglomerative (Ward)** | 0.3921 | 1.1000 | 2,984.62 | 0.878 | 0.4549 | 0.3701 | 76.0% | 0.6533 |

![Internal Metrics](file:///home/yilu/Documents/ML_Group/outputs/figures/algorithm_internal_metrics.png)
![External Validation Scores](file:///home/yilu/Documents/ML_Group/outputs/figures/external_validation_scores.png)
![Validation Confusion Matrices](file:///home/yilu/Documents/ML_Group/outputs/figures/validation_confusion_matrices.png)

### Comparative Discussion
1. **K-Means (Best Speed & Global Compactness):** Delivers the highest Silhouette (`0.4332`), highest Calinski–Harabasz (`3,555.75`), ties for highest external accuracy (`77.5%`, `ARI = 0.5395`), and runs in **`0.060s`** with $O(N \cdot k \cdot d)$ scalability.
2. **K-Medoids (`KMedoidsPAM`, Best Davies–Bouldin & Prototype Interpretability):** Achieves the lowest Davies–Bouldin Index (`0.9700`), identical external alignment (`ARI = 0.5395`, `77.5%`), and outputs real comments as medoids resistant to outlier distortion—at the cost of $O(N^2)$ pairwise distance memory and `2.765s` runtime.
   - *Why K-Means and K-Medoids share identical 200-sample external scores:* Across the full `5,404`-comment dataset, K-Means and K-Medoids agree on **`5,316 / 5,404` (`98.37%`)** comments and differ on only `88` boundary points (`2,648/1,022/1,734` vs. `2,707/1,033/1,664`). All `200` comments in the stratified reference sample happen to fall within the `98.37%` consensus region (`200/200` identical predictions), yielding identical `ARI`, `NMI`, `Accuracy`, and `Macro-F1` on that sample while their full-corpus partitions and internal indices remain distinct.
3. **Agglomerative Hierarchical Clustering (Best Negative Recall & Structural Hierarchy):** Captures **90.3%** of Negative comments (`56/62`) and constructs a full-corpus dendrogram revealing sub-topic merge structure (`4,963 / 5,404 = 91.84%` agreement with K-Means), though greedy merges reduce global compactness (`Silhouette = 0.3921`, `ARI = 0.4549`) and limit scale to $O(N^2)$ memory.

---

## 6. Limitations of Unsupervised Sentiment Analysis (Error Analysis)
Examining the `45/200` K-Means disagreements in [validation_mismatches.csv](file:///home/yilu/Documents/ML_Group/outputs/tables/validation_mismatches.csv) reveals four recurring limitations:
1. **Sarcasm & Irony:** Comments such as `"Tele Birr is a phenomenal digital wallet solution!... borrow up to 15,000 birr at a mere 21% service charge... generous two-month repayment window"` use positive adjectives sarcastically to criticize loan fees.
2. **Mixed Sentiments:** Reviews combining strong praise with sharp criticism—e.g. `"its one of the best mobile apps, you can get but the transaction fees are nothing short of robbery"` or `"nice app bit financial intervention on interest rate is not emaginw society livelihood"`—often pull centroids toward `Positive` or `Neutral`.
3. **Multilingual & Low-Resource Variants:** Code-switched or transliterated expressions (`"Kaxam meqe ap"`, `"Yes gude"`, `"Jeginoch kezih belayi..."`, `"teሌ አወዳቸዋለዉ"`, `"ጥሩመተግበርያነው"` without spacing) miss fixed lexical tokens and fall into `Neutral` (accounting for the lower `0.316` F1 on the small 20-comment `Neutral` class).
4. **Context-Dependent Expressions:** Domain-specific complaints like `"way use only mobile data"`, `"In Islam, it is forbidden for Muslims to both receive and pay interest (Riba)"`, or `"The transaction fees are unreasonably high"` express dissatisfaction without generic negative keywords (`bad`, `crash`, `error`).
