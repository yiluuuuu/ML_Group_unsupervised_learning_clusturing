# Unsupervised Sentiment Analysis of Ethiopian Social Media Comments on Ethio Telecom (telebirr)

Machine Learning Assignment-2 project comparing **K-Means**, **K-Medoids (`KMedoidsPAM`)**, and **Agglomerative Hierarchical Clustering (Ward linkage)** ($k = 3$: *Positive*, *Neutral*, *Negative*) on **5,404 audited real-world comments** (filtered from **12,510 raw comments**) evaluating **Ethio Telecom's telebirr** platform across **Google Play Store**, **YouTube**, and **Apple App Store**.

**Instructor:** Dr. Fantahun  
**Group Members:** Yilkal Bewuketu, Yonatan Alebachew, Zelalem Mengistu, Worku Mengesah (see [GROUP_MEMBERS.md](GROUP_MEMBERS.md))  
**Live Streamlit App:** https://mlgroupunsupervisedlearningclusturing-adh58skdalzg4f2fg9wvht.streamlit.app/

---

## 1. Project Structure

```text
ML_Assignment_2_Final/
├── README.md
├── DATA_COLLECTION_DOC.md / .pdf        # Source URLs, collection methods, filtering audit
├── ANALYSIS_REPORT.md / .pdf            # Technical report with methodology, metrics, & error analysis
├── PRESENTATION_OUTLINE.md
├── telebirr_Sentiment_Analysis_Presentation.pptx   # 14-slide presentation deck with charts
├── telebirr_sentiment_clustering.ipynb  # Executed Jupyter Notebook (all tables & figures inline)
├── requirements.txt
├── data/
│   ├── raw/                             # Untouched original scraped datasets (12,510 comments)
│   │   ├── google_play_raw.csv          # 8,874 reviews
│   │   ├── youtube_raw.csv              # 3,410 comments
│   │   ├── apple_appstore_raw.csv       # 226 reviews
│   │   └── telebirr_raw_combined.csv    # 12,510 combined raw rows
│   └── processed/
│       ├── telebirr_cleaned.csv         # 5,404 audited relevant comments
│       ├── telebirr_clustered.csv       # 5,404 comments + K-Means/K-Medoids/Agglomerative labels & topics
│       ├── manual_annotation_sample.csv # 200 reference validation rows audited against raw text
│       └── annotation_blind_200.csv     # Blind 200-row sheet for independent human sign-off
├── src/
│   ├── 01_collect_data.py               # Multi-platform scraping (Google Play, Apple RSS, YouTube)
│   ├── 02_preprocess_and_eda.py         # Relevance audit, multilingual cleaning, language ID, EDA plots
│   ├── 03_clustering_and_evaluation.py  # TF-IDF + LSA + handcrafted cues; K-Means, K-Medoids, Ward
│   ├── 04_manual_validation_and_analysis.py # ARI, NMI, Accuracy, Macro-F1, confusion matrices
│   ├── build_notebook.py                # Generates telebirr_sentiment_clustering.ipynb
│   └── export_deliverables.py           # Generates PDFs and .pptx presentation
└── outputs/
    ├── figures/                         # 10 high-resolution PNG charts & visualizations
    └── tables/                          # Metrics CSVs, cross-tabs, and JSON profiles
```

---

## 2. Installation Requirements

- **Python:** 3.10+ (tested on Python 3.14.4)
- Install dependencies inside a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Key libraries used:
`google-play-scraper`, `yt-dlp`, `requests`, `beautifulsoup4`, `pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `wordcloud`, `langdetect`, `nltk`, `jupyter`, `nbformat`, `ipykernel`, `python-pptx`, `markdown`, `weasyprint`.

---

## 3. How to Execute the Pipeline & Jupyter Notebook

### Option A: Open and Run the Executed Jupyter Notebook
```bash
source .venv/bin/activate
jupyter notebook telebirr_sentiment_clustering.ipynb
```
Or re-execute it headlessly from start to finish:
```bash
jupyter nbconvert --to notebook --execute --inplace telebirr_sentiment_clustering.ipynb
```

### Option B: Run the Modular Pipeline Scripts
*(Skip step `01` if you want to reproduce directly from the preserved raw dataset in `data/raw/telebirr_raw_combined.csv`.)*
```bash
source .venv/bin/activate
python src/02_preprocess_and_eda.py
python src/03_clustering_and_evaluation.py
python src/04_manual_validation_and_analysis.py
python src/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace telebirr_sentiment_clustering.ipynb
```

### Option C: Launch Interactive Streamlit Dashboard
```bash
source .venv/bin/activate
streamlit run app.py
```
For **Streamlit Community Cloud**, connect the GitHub repository and set the main file path to `app.py`.

---

## 4. Summary of Key Findings ($N = 5,404$)

| Algorithm | Silhouette (↑) | Davies–Bouldin (↓) | Calinski–Harabasz (↑) | Runtime (s) | ARI (↑) | NMI (↑) | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **K-Means** | **0.4332** | 0.9896 | **3,555.75** | **0.060** | **0.5395** | **0.4197** | **77.5%** | **0.6663** |
| **K-Medoids (`KMedoidsPAM`)** | 0.4318 | **0.9700** | 3,523.30 | 2.765 | **0.5395** | **0.4197** | **77.5%** | **0.6663** |
| **Agglomerative (Ward)** | 0.3921 | 1.1000 | 2,984.62 | 0.878 | 0.4549 | 0.3701 | 76.0% | 0.6533 |

*Note on validation provenance:* The 200 reference sentiment labels in `data/processed/manual_annotation_sample.csv` were audited and verified directly against the original raw `comment_text` during project audit (not claimed as an independent multi-human annotator study); `data/processed/annotation_blind_200.csv` is included for independent human review/sign-off.

