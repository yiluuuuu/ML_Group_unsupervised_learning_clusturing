"""Generate the self-contained Jupyter Notebook for Deliverable 3."""

from pathlib import Path
import nbformat as nbf

BASE_DIR = Path(__file__).resolve().parent.parent
nb = nbf.v4.new_notebook()

cells = [
    nbf.v4.new_markdown_cell(
        "# Unsupervised Sentiment Analysis of Ethiopian Social Media Comments on Ethio Telecom (telebirr)\n"
        "**Algorithms Compared:** K-Means, K-Medoids (`KMedoidsPAM`), and Agglomerative Hierarchical Clustering ($k = 3$)\n\n"
        "This notebook reproduces and displays the audited pipeline on **5,404 relevant comments** "
        "(retained from **12,510 raw comments**) that directly evaluate **Ethio Telecom (telebirr)** across "
        "**Google Play Store**, **YouTube**, and **Apple App Store**, excluding video/tutorial/giveaway/non-opinion noise.\n\n"
        "**Pipeline Scripts:** `src/01_collect_data.py`, `src/02_preprocess_and_eda.py`, "
        "`src/03_clustering_and_evaluation.py`, and `src/04_manual_validation_and_analysis.py`."
    ),
    nbf.v4.new_code_cell(
        "import json\n"
        "import sys\n"
        "from pathlib import Path\n\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import seaborn as sns\n"
        "from IPython.display import Image, display\n\n"
        "sys.path.insert(0, str(Path('src').resolve()))\n"
        "pd.set_option('display.max_colwidth', 120)\n"
        "sns.set_theme(style='whitegrid')\n"
        "print('Notebook environment ready.')"
    ),
    nbf.v4.new_markdown_cell(
        "## 1. Audited Dataset Overview & Preprocessing Summary\n"
        "Raw data (`12,510` comments) is preserved untouched in `data/raw/telebirr_raw_combined.csv`. "
        "Strict relevance filtering retains `5,404` comments evaluating Ethio Telecom / telebirr."
    ),
    nbf.v4.new_code_cell(
        "with open('outputs/tables/preprocessing_summary.json', 'r', encoding='utf-8') as f:\n"
        "    prep_stats = json.load(f)\n"
        "print(json.dumps(prep_stats, indent=2, ensure_ascii=False))\n\n"
        "df = pd.read_csv('data/processed/telebirr_clustered.csv')\n"
        "print(f'Audited cleaned dataset shape: {df.shape}')\n"
        "display(df[['comment_id', 'source_platform', 'channel_or_app', 'detected_language', 'published_year', 'clean_text']].head(8))"
    ),
    nbf.v4.new_code_cell(
        "display(Image(filename='outputs/figures/eda_platform_language.png'))\n"
        "display(Image(filename='outputs/figures/eda_yearly_distribution.png'))"
    ),
    nbf.v4.new_markdown_cell(
        "## 2. Hybrid Feature Space (TF-IDF + LSA + Handcrafted Sentiment Indicators) & Clustering\n"
        "We combine **TF-IDF** (unigrams + bigrams), **LSA (`TruncatedSVD`, 20D, weight 0.35)**, and **handcrafted multilingual sentiment, negation, and inquiry indicators (6D, weight 0.65)** into one unified L2-normalized matrix `X_comb`, and compare against a Pure TF-IDF + LSA baseline."
    ),
    nbf.v4.new_code_cell(
        "master_df = pd.read_csv('outputs/tables/master_algorithm_comparison.csv')\n"
        "display(master_df)\n\n"
        "with open('outputs/tables/clustering_analysis.json', 'r', encoding='utf-8') as f:\n"
        "    analysis = json.load(f)\n"
        "print('Baseline Pure TF-IDF + LSA (100D):', analysis['baseline_pure_tfidf'])"
    ),
    nbf.v4.new_markdown_cell(
        "## 3. Cluster Interpretation: Top Terms & Representative Comments / Medoids"
    ),
    nbf.v4.new_code_cell(
        "for algo in ['K-Means', 'K-Medoids', 'Agglomerative']:\n"
        "    print(f'\\n==================== {algo} ====================')\n"
        "    for sent in ['Positive', 'Neutral', 'Negative']:\n"
        "        info = analysis['algorithms'][algo]['clusters'][sent]\n"
        "        print(f\"{sent}: {info['count']} ({info['percentage']}%)\")\n"
        "        print('  Top terms:', ', '.join(info['top_terms'][:12]))\n"
        "        print('  Representative:', info['representative_comments'][0][:120])"
    ),
    nbf.v4.new_markdown_cell(
        "## 4. Cluster Visualizations (PCA, t-SNE, Full-Corpus Dendrogram, Word Clouds)"
    ),
    nbf.v4.new_code_cell(
        "display(Image(filename='outputs/figures/clustering_pca_tsne.png'))\n"
        "display(Image(filename='outputs/figures/hierarchical_dendrogram.png'))\n"
        "display(Image(filename='outputs/figures/cluster_wordclouds.png'))"
    ),
    nbf.v4.new_markdown_cell(
        "## 5. Cross-Platform, Temporal, and Service-Topic Sentiment Breakdown"
    ),
    nbf.v4.new_code_cell(
        "display(pd.read_csv('outputs/tables/sentiment_by_platform_pct.csv'))\n"
        "display(pd.read_csv('outputs/tables/sentiment_by_year_pct.csv'))\n"
        "display(pd.read_csv('outputs/tables/sentiment_by_topic_pct.csv'))\n"
        "display(Image(filename='outputs/figures/sentiment_by_platform.png'))\n"
        "display(Image(filename='outputs/figures/sentiment_by_year_and_topic.png'))"
    ),
    nbf.v4.new_markdown_cell(
        "## 6. External Evaluation (200 Audited Reference Comments) & Error Analysis\n"
        "*Provenance note:* The 200 reference labels in `data/processed/manual_annotation_sample.csv` were verified against original `comment_text` during project audit; `data/processed/annotation_blind_200.csv` is also provided for independent student/team sign-off."
    ),
    nbf.v4.new_code_cell(
        "display(Image(filename='outputs/figures/algorithm_internal_metrics.png'))\n"
        "display(Image(filename='outputs/figures/external_validation_scores.png'))\n"
        "display(Image(filename='outputs/figures/validation_confusion_matrices.png'))\n\n"
        "mismatches = pd.read_csv('outputs/tables/validation_mismatches.csv')\n"
        "print(f'K-Means disagreements with reference labels: {len(mismatches)}/200')\n"
        "display(mismatches.head(10))"
    ),
]

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}

out_nb = BASE_DIR / "telebirr_sentiment_clustering.ipynb"
with open(out_nb, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Wrote {out_nb}")
