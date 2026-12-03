"""Unsupervised sentiment clustering and comparative analysis for Ethio Telecom (telebirr).

Implements Stages 3.B, 3.C, 3.D, and internal evaluation in Section 4:
1. Hybrid L2-normalized feature representation combining:
   - TF-IDF (unigrams + bigrams, sublinear TF)
   - LSA (TruncatedSVD, 20D semantic projection)
   - Handcrafted multilingual sentiment, negation, and inquiry indicators (6D)
2. Three clustering algorithms (k = 3) on the identical unified matrix X_comb:
   - K-Means (centroid-based, Euclidean/cosine on L2-normalized vectors)
   - K-Medoids (Park & Jun Voronoi initialization + exact FastPAM1 swap refinement)
   - Agglomerative Hierarchical Clustering (Ward linkage, full-corpus dendrogram)
3. Cluster interpretation, cross-platform/temporal/topic analysis, and figures.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    pairwise_distances,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler, normalize
from wordcloud import WordCloud

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_PATH = BASE_DIR / "data" / "processed" / "telebirr_cleaned.csv"
PROC_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "outputs" / "figures"
TAB_DIR = BASE_DIR / "outputs" / "tables"

for d in (PROC_DIR, FIG_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Handcrafted multilingual sentiment indicator lexicons (English, Amharic Ge'ez, Amharic-Latin, Afaan Oromoo)
POS_WORDS = {
    "good", "great", "best", "nice", "love", "awesome", "amaz", "excel", "fast", "easi",
    "helpful", "thank", "perfect", "fantast", "wonder", "reliabl", "safe", "secur",
    "conveni", "cool", "fine", "wow", "enjoy", "smooth", "impress", "brilliant",
    "satisfi", "recommend", "happi", "appreci", "congrat", "bravo", "smart", "simpl",
    "like", "fun", "first", "choic", "forev",
    "ጥሩ", "ምርጥ", "አሪፍ", "ቀላል", "እናመሰግናለን", "ምቹ", "ፈጣን", "አስተማማኝ", "መልካም",
    "በርቱ", "ምርጫዬ", "ምርጫ", "አንደኛ", "ቆንጆ", "ተመቸኝ", "ደስ", "እጅግ", "አመሰግናለሁ", "ጠቀመኝ",
    "gaarii", "gariidha", "galatoomi", "galatooma", "bareeda", "babbareedaa", "jabaadha",
    "jaalladhe", "jalladha", "jalladhaa", "betam", "konjo", "arif", "tiru", "ameseginalehu", "ameseginalew", "melkam",
}

NEG_WORDS = {
    "bad", "worst", "poor", "slow", "error", "issu", "problem", "crash", "fail", "broken",
    "useless", "terribl", "horribl", "scam", "bug", "lag", "freez", "stuck", "cannot",
    "unabl", "miss", "deduct", "lost", "fraud", "expens", "annoy", "disappoint", "hate",
    "trash", "garbag", "rubbish", "stupid", "cheat", "steal", "thief", "lie", "wrong",
    "block", "lock", "delay", "hang", "difficult", "hard", "confus", "complain",
    "unfortun", "suck", "pathet", "fix", "weak",
    "ችግር", "አይሰራም", "መጥፎ", "ዘገምተኛ", "ቀርፋፋ", "ውሸት", "ሌባ", "አልሰራም", "ተበላሸ",
    "አልተሳካም", "ስህተት", "ቆሟል", "አያስገባም", "አይከፍትም", "አሰልቺ", "ከባድ", "ውድ",
    "ayseram", "ayiseram", "alseram", "rakkoo", "alchalem", "alchalum",
}

NEGATION_WORDS = {"not", "no", "never", "nor", "neither", "cannot", "without", "noth", "hin", "miti"}

INQUIRY_WORDS = {
    "how", "what", "why", "when", "where", "which", "pleas", "help", "question", "info",
    "explain", "guide", "tutorial", "possibl", "avail", "whether", "could", "would",
    "እንዴት", "ለምን", "ምን", "ይቻላል", "ጥያቄ", "እባክዎን", "እባካችሁ", "ንገሩኝ", "አሳዩኝ",
    "akkam", "maal", "indet", "endet", "lemin",
}


class KMedoidsPAM:
    """K-Medoids clustering using multi-start Voronoi (Park & Jun) + exact PAM swap refinement."""

    def __init__(self, n_clusters: int = 3, max_iter: int = 100, n_init: int = 15, random_state: int = 42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.n_init = n_init
        self.random_state = random_state
        self.medoid_indices_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float = float("inf")

    def _refine_swaps(self, dist_matrix: np.ndarray, medoids: np.ndarray, max_swaps: int = 30) -> tuple[np.ndarray, np.ndarray, float]:
        """Exact PAM 1-swap refinement: test replacing each medoid with non-medoid candidates."""
        n = dist_matrix.shape[0]
        medoids = medoids.copy()
        d_to_m = dist_matrix[:, medoids]
        nearest_idx = np.argmin(d_to_m, axis=1)
        d1 = d_to_m[np.arange(n), nearest_idx]
        # Second-nearest medoid distance for each point
        d_sorted = np.sort(d_to_m, axis=1)
        d2 = d_sorted[:, 1] if self.n_clusters > 1 else d1
        current_cost = float(d1.sum())

        for _ in range(max_swaps):
            best_delta = -1e-9
            best_swap = None
            med_set = set(medoids.tolist())
            # Evaluate candidate non-medoids in chunks for memory efficiency
            candidates = np.array([i for i in range(n) if i not in med_set], dtype=int)

            for m_pos in range(self.n_clusters):
                is_curr_m = nearest_idx == m_pos
                # Reassignment cost if current medoid m_pos is removed (falls back to d2)
                removal_loss = np.where(is_curr_m, d2 - d1, 0.0)
                base_d = np.where(is_curr_m, d2, d1)

                # Vectorized evaluation over candidate blocks
                for start in range(0, len(candidates), 512):
                    cand_block = candidates[start : start + 512]
                    d_cand = dist_matrix[:, cand_block]  # (n, B)
                    # Total new cost if medoids[m_pos] -> cand: sum(min(base_d, d_cand))
                    new_dists = np.minimum(base_d[:, None], d_cand)
                    deltas = new_dists.sum(axis=0) - current_cost
                    min_i = int(np.argmin(deltas))
                    if deltas[min_i] < best_delta:
                        best_delta = float(deltas[min_i])
                        best_swap = (m_pos, int(cand_block[min_i]))

            if best_swap is None:
                break
            m_pos, new_med = best_swap
            medoids[m_pos] = new_med
            d_to_m = dist_matrix[:, medoids]
            nearest_idx = np.argmin(d_to_m, axis=1)
            d1 = d_to_m[np.arange(n), nearest_idx]
            d_sorted = np.sort(d_to_m, axis=1)
            d2 = d_sorted[:, 1] if self.n_clusters > 1 else d1
            current_cost = float(d1.sum())

        return medoids, nearest_idx, current_cost

    def fit(self, dist_matrix: np.ndarray) -> "KMedoidsPAM":
        n = dist_matrix.shape[0]
        rng = np.random.default_rng(self.random_state)
        best_cost = float("inf")
        best_medoids = None
        best_labels = None

        for init_run in range(self.n_init):
            if init_run == 0:
                medoids = [int(np.argmin(dist_matrix.sum(axis=1)))]
                for _ in range(1, self.n_clusters):
                    min_d = dist_matrix[:, medoids].min(axis=1)
                    medoids.append(int(np.argmax(min_d)))
                medoids = np.array(medoids, dtype=int)
            else:
                medoids = rng.choice(n, size=self.n_clusters, replace=False)

            labels = np.argmin(dist_matrix[:, medoids], axis=1)
            for _ in range(self.max_iter):
                new_medoids = medoids.copy()
                for c in range(self.n_clusters):
                    members = np.where(labels == c)[0]
                    if len(members) == 0:
                        continue
                    sub_d = dist_matrix[np.ix_(members, members)]
                    new_medoids[c] = members[int(np.argmin(sub_d.sum(axis=1)))]

                new_labels = np.argmin(dist_matrix[:, new_medoids], axis=1)
                if np.array_equal(new_medoids, medoids) and np.array_equal(new_labels, labels):
                    break
                medoids = new_medoids
                labels = new_labels

            total_cost = float(dist_matrix[np.arange(n), medoids[labels]].sum())
            if total_cost < best_cost:
                best_cost = total_cost
                best_medoids = medoids.copy()
                best_labels = labels.copy()

        # Apply exact PAM 1-swap refinement to the best Voronoi solution
        best_medoids, best_labels, best_cost = self._refine_swaps(dist_matrix, best_medoids)
        self.medoid_indices_ = best_medoids
        self.labels_ = best_labels
        self.inertia_ = best_cost
        return self


def build_feature_matrix(df: pd.DataFrame):
    """Build unified L2-normalized feature matrix: TF-IDF + LSA (20D) + handcrafted sentiment indicators (6D)."""
    feats = []
    pos_scores = []
    neg_scores = []
    inq_scores = []

    for disp, proc in zip(df["clean_text"].fillna(""), df["processed_text"].fillna("")):
        toks = proc.split()
        n_tok = max(len(toks), 1)
        pos_hits = sum(1 for t in toks if t in POS_WORDS)
        neg_hits = sum(1 for t in toks if t in NEG_WORDS)
        negation_hits = sum(1 for t in toks if t in NEGATION_WORDS)

        negated_pos = 0
        for i in range(len(toks) - 1):
            if toks[i] in NEGATION_WORDS and toks[i + 1] in POS_WORDS:
                negated_pos += 1

        eff_pos = max(0, pos_hits - negated_pos)
        eff_neg = neg_hits + negated_pos + (0.6 * negation_hits if pos_hits == 0 else 0.0)
        inq_hits = sum(1 for t in toks if t in INQUIRY_WORDS) + (1.0 if "?" in disp else 0.0)
        excl = min(disp.count("!"), 3) / 3.0

        pos_ratio = eff_pos / (n_tok ** 0.5)
        neg_ratio = eff_neg / (n_tok ** 0.5)
        inq_ratio = inq_hits / (n_tok ** 0.5)
        net_pol = pos_ratio - neg_ratio
        has_pol = 1.0 if (eff_pos + eff_neg) > 0 else 0.0

        feats.append([pos_ratio, neg_ratio, net_pol, inq_ratio, has_pol, excl])
        pos_scores.append(eff_pos)
        neg_scores.append(eff_neg)
        inq_scores.append(inq_hits)

    X_lex = StandardScaler().fit_transform(np.array(feats, dtype=np.float32))
    vec = TfidfVectorizer(min_df=3, max_df=0.85, ngram_range=(1, 2), sublinear_tf=True, max_features=8000)
    X_tfidf = vec.fit_transform(df["processed_text"].fillna(""))

    svd_base = TruncatedSVD(n_components=100, random_state=42)
    X_svd_base = normalize(svd_base.fit_transform(X_tfidf), norm="l2")

    svd_sem = TruncatedSVD(n_components=20, random_state=42)
    X_svd_sem = normalize(svd_sem.fit_transform(X_tfidf), norm="l2")

    X_comb = normalize(np.hstack([0.35 * X_svd_sem, 0.65 * normalize(X_lex, norm="l2")]), norm="l2")

    cue_df = pd.DataFrame({"pos_cue": pos_scores, "neg_cue": neg_scores, "inq_cue": inq_scores})
    return X_comb, X_svd_base, X_tfidf, vec, cue_df


def map_clusters_to_sentiments(labels: np.ndarray, cue_df: pd.DataFrame) -> tuple[dict[int, str], np.ndarray]:
    """Map raw cluster IDs (0,1,2) to Positive / Neutral / Negative using cluster-level cue profiles."""
    cluster_stats = {}
    for c in range(3):
        sub = cue_df[labels == c]
        cluster_stats[c] = {
            "pos_mean": float(sub["pos_cue"].mean()),
            "neg_mean": float(sub["neg_cue"].mean()),
            "net_mean": float((sub["pos_cue"] - sub["neg_cue"]).mean()),
        }
    ordered = sorted(cluster_stats.keys(), key=lambda k: cluster_stats[k]["net_mean"], reverse=True)
    mapping = {ordered[0]: "Positive", ordered[1]: "Neutral", ordered[2]: "Negative"}
    mapped = np.array([mapping[int(lbl)] for lbl in labels])
    return mapping, mapped


def classify_topic(text: str) -> str:
    """Assign high-level telebirr service topic for Section 3.D topic comparison."""
    t = str(text).lower()
    if re.search(r"(loan|credit|mala|sanduq|borrow|repay|interest|ብድር|ልበደር|መበደር)", t):
        return "Loan & Credit (Mala/Sanduq)"
    if re.search(r"(fayda|national id|digital id|ፋይዳ|መታወቂያ|verify|verification|kyc)", t):
        return "Digital ID / Fayda KYC"
    if re.search(r"(update|version|crash|open|bug|lag|slow|freeze|hang|install|download)", t):
        return "App Performance & Updates"
    if re.search(r"(otp|pin|password|login|sign|register|network|wifi|connection|sms|code|ሲም|አካውንት|አይሰራም)", t):
        return "Login, OTP & Connectivity"
    if re.search(r"(transfer|send|bank|payment|pay|fee|charge|deduct|transaction|balance|ባንክ|ገንዘብ|ክፍያ|ብር)", t):
        return "Transfers, Payments & Fees"
    return "General Experience & Praise"


def main() -> None:
    df = pd.read_csv(CLEAN_PATH)
    X_comb, X_svd_base, X_tfidf, vec, cue_df = build_feature_matrix(df)
    terms = np.array(vec.get_feature_names_out())

    # 1. Ablation baseline on Pure TF-IDF + LSA (100D) without handcrafted indicators
    km_base = KMeans(n_clusters=3, random_state=42, n_init=20).fit(X_svd_base)
    baseline_metrics = {
        "representation": "Pure TF-IDF + LSA (100D)",
        "silhouette": round(float(silhouette_score(X_svd_base, km_base.labels_)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X_svd_base, km_base.labels_)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(X_svd_base, km_base.labels_)), 2),
        "cluster_sizes": [int(x) for x in np.bincount(km_base.labels_)],
    }

    results = {"baseline_pure_tfidf": baseline_metrics, "algorithms": {}}
    df_out = df.copy()
    df_out["topic_category"] = [classify_topic(t) for t in df_out["clean_text"]]

    # 2. K-Means
    t0 = time.perf_counter()
    km = KMeans(n_clusters=3, random_state=42, n_init=25)
    km_raw = km.fit_predict(X_comb)
    km_time = time.perf_counter() - t0
    km_map, km_sent = map_clusters_to_sentiments(km_raw, cue_df)
    df_out["kmeans_sentiment"] = km_sent

    # 3. K-Medoids (Voronoi + FastPAM1 swap refinement)
    t0 = time.perf_counter()
    dist_mat = pairwise_distances(X_comb, metric="euclidean").astype(np.float32)
    kmed = KMedoidsPAM(n_clusters=3, max_iter=100, n_init=15, random_state=42).fit(dist_mat)
    kmed_time = time.perf_counter() - t0
    kmed_raw = kmed.labels_
    kmed_map, kmed_sent = map_clusters_to_sentiments(kmed_raw, cue_df)
    df_out["kmedoids_sentiment"] = kmed_sent

    # 4. Agglomerative Hierarchical Clustering (Ward linkage)
    t0 = time.perf_counter()
    agg = AgglomerativeClustering(n_clusters=3, linkage="ward")
    agg_raw = agg.fit_predict(X_comb)
    agg_time = time.perf_counter() - t0
    agg_map, agg_sent = map_clusters_to_sentiments(agg_raw, cue_df)
    df_out["hierarchical_sentiment"] = agg_sent

    algo_configs = [
        ("K-Means", km_raw, km_sent, km_map, km_time),
        ("K-Medoids", kmed_raw, kmed_sent, kmed_map, kmed_time),
        ("Agglomerative", agg_raw, agg_sent, agg_map, agg_time),
    ]

    metrics_rows = []
    cluster_profiles = {}

    for name, raw_lbl, sent_lbl, mapping, elapsed in algo_configs:
        sil = float(silhouette_score(X_comb, raw_lbl))
        db = float(davies_bouldin_score(X_comb, raw_lbl))
        ch = float(calinski_harabasz_score(X_comb, raw_lbl))

        counts = pd.Series(sent_lbl).value_counts().to_dict()
        pcts = {k: round(100.0 * v / len(df_out), 2) for k, v in counts.items()}

        metrics_rows.append(
            {
                "Algorithm": name,
                "Silhouette_Score": round(sil, 4),
                "Davies_Bouldin_Index": round(db, 4),
                "Calinski_Harabasz_Index": round(ch, 2),
                "Runtime_Seconds": round(elapsed, 3),
                "Positive_Count": int(counts.get("Positive", 0)),
                "Neutral_Count": int(counts.get("Neutral", 0)),
                "Negative_Count": int(counts.get("Negative", 0)),
            }
        )

        prof = {}
        centroids = {}
        for cid, sname in mapping.items():
            idx = np.where(raw_lbl == cid)[0]
            centroids[sname] = X_comb[idx].mean(axis=0)
            mean_tfidf = np.asarray(X_tfidf[idx].mean(axis=0)).ravel()
            top_terms = terms[np.argsort(mean_tfidf)[::-1][:15]].tolist()

            dists_to_c = np.linalg.norm(X_comb[idx] - centroids[sname], axis=1)
            rep_indices = idx[np.argsort(dists_to_c)[:6]]
            reps = [df_out.iloc[r]["clean_text"] for r in rep_indices]
            if name == "K-Medoids" and kmed.medoid_indices_ is not None:
                med_idx = int(kmed.medoid_indices_[cid])
                med_text = df_out.iloc[med_idx]["clean_text"]
                if med_text not in reps:
                    reps = [f"[MEDOID] {med_text}"] + reps[:5]
                else:
                    reps[reps.index(med_text)] = f"[MEDOID] {med_text}"

            prof[sname] = {
                "count": int(len(idx)),
                "percentage": pcts.get(sname, 0.0),
                "top_terms": top_terms,
                "representative_comments": reps,
            }

        sent_order = ["Positive", "Neutral", "Negative"]
        cmat = np.zeros((3, 3))
        for i, s1 in enumerate(sent_order):
            for j, s2 in enumerate(sent_order):
                cmat[i, j] = round(float(np.linalg.norm(centroids[s1] - centroids[s2])), 4)

        cluster_profiles[name] = {
            "clusters": prof,
            "centroid_distance_matrix": pd.DataFrame(cmat, index=sent_order, columns=sent_order).to_dict(),
        }

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(TAB_DIR / "internal_clustering_metrics.csv", index=False)
    results["algorithms"] = cluster_profiles

    with open(TAB_DIR / "clustering_analysis.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    df_out.to_csv(PROC_DIR / "telebirr_clustered.csv", index=False)

    print("=== INTERNAL METRICS COMPARISON (N = {:,}) ===".format(len(df_out)))
    print(metrics_df.to_string(index=False))
    print("\nBaseline Pure TF-IDF+LSA:", baseline_metrics)

    # --- VISUALIZATIONS ---
    sns.set_theme(style="whitegrid")
    sent_palette = {"Positive": "#2ca02c", "Neutral": "#1f77b4", "Negative": "#d62728"}
    sent_order = ["Positive", "Neutral", "Negative"]

    pca_2d = PCA(n_components=2, random_state=42).fit_transform(X_comb)
    rng = np.random.default_rng(42)
    vis_idx = rng.choice(len(df_out), size=min(3000, len(df_out)), replace=False)
    tsne_2d = TSNE(n_components=2, perplexity=35, random_state=42, init="pca", learning_rate="auto").fit_transform(X_comb[vis_idx])

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for col, (name, col_name) in enumerate(
        [("K-Means", "kmeans_sentiment"), ("K-Medoids", "kmedoids_sentiment"), ("Agglomerative (Ward)", "hierarchical_sentiment")]
    ):
        for s in sent_order:
            m_all = df_out[col_name].values == s
            axes[0, col].scatter(pca_2d[m_all, 0], pca_2d[m_all, 1], s=8, alpha=0.45, color=sent_palette[s], label=s)
            m_vis = df_out.iloc[vis_idx][col_name].values == s
            axes[1, col].scatter(tsne_2d[m_vis, 0], tsne_2d[m_vis, 1], s=10, alpha=0.55, color=sent_palette[s], label=s)

        axes[0, col].set_title(f"{name} — PCA Projection", fontweight="bold")
        axes[0, col].set_xlabel("PC1")
        axes[0, col].set_ylabel("PC2")
        axes[0, col].legend(markerscale=2, fontsize=8)

        axes[1, col].set_title(f"{name} — t-SNE Projection (n=3,000)", fontweight="bold")
        axes[1, col].set_xlabel("t-SNE 1")
        axes[1, col].set_ylabel("t-SNE 2")
        axes[1, col].legend(markerscale=2, fontsize=8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "clustering_pca_tsne.png", dpi=220)
    plt.close()

    # Full-dataset Ward Hierarchical Dendrogram (truncated to top 30 merges)
    Z = linkage(X_comb, method="ward")
    fig, ax = plt.subplots(figsize=(12, 5.5))
    dendrogram(Z, truncate_mode="lastp", p=30, leaf_rotation=90.0, leaf_font_size=8.0, show_contracted=True, ax=ax)
    ax.set_title(f"Agglomerative Hierarchical Dendrogram (Full Corpus N={len(df_out):,}, Ward Linkage, p=30)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Merged Sub-Cluster (Sample Count)")
    ax.set_ylabel("Ward Linkage Distance")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "hierarchical_dendrogram.png", dpi=220)
    plt.close()

    # Word Clouds (Latin tokens rendered cleanly; Amharic terms summarized in cluster tables)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    colormaps = {"Positive": "Greens", "Neutral": "Blues", "Negative": "Reds"}
    for ax, s in zip(axes, sent_order):
        sub_texts = df_out.loc[df_out["kmeans_sentiment"] == s, "processed_text"].fillna("")
        latin_corpus = " ".join(re.findall(r"[a-z]{2,}", " ".join(sub_texts)))
        wc = WordCloud(width=600, height=400, background_color="white", colormap=colormaps[s], max_words=80, collocations=True).generate(latin_corpus)
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        n_s = int((df_out["kmeans_sentiment"] == s).sum())
        ax.set_title(f"{s} Cluster (n={n_s:,})", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "cluster_wordclouds.png", dpi=220)
    plt.close()

    plat_ct = pd.crosstab(df_out["source_platform"], df_out["kmeans_sentiment"], normalize="index") * 100
    plat_ct = plat_ct[[c for c in sent_order if c in plat_ct.columns]]
    plat_ct.to_csv(TAB_DIR / "sentiment_by_platform_pct.csv")

    ax = plat_ct.plot(kind="bar", stacked=True, figsize=(9, 5), color=[sent_palette[c] for c in plat_ct.columns])
    ax.set_title("Sentiment Distribution Across Source Platforms (K-Means)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Percentage of Comments (%)")
    ax.set_xlabel("")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(title="Sentiment", bbox_to_anchor=(1.02, 1), loc="upper left")
    for c_container in ax.containers:
        ax.bar_label(c_container, fmt="%.1f%%", label_type="center", color="white", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "sentiment_by_platform.png", dpi=220)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    yr_ct = pd.crosstab(df_out["published_year"].dropna().astype(int), df_out.loc[df_out["published_year"].notna(), "kmeans_sentiment"], normalize="index") * 100
    yr_ct = yr_ct[[c for c in sent_order if c in yr_ct.columns]]
    yr_ct.to_csv(TAB_DIR / "sentiment_by_year_pct.csv")
    yr_ct.plot(kind="line", marker="o", ax=axes[0], color=[sent_palette[c] for c in yr_ct.columns], linewidth=2.2)
    axes[0].set_title("Sentiment Trends by Publication Year (2021–2026)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Share of Comments (%)")
    axes[0].set_xlabel("Year")
    axes[0].grid(True, alpha=0.3)

    top_ct = pd.crosstab(df_out["topic_category"], df_out["kmeans_sentiment"], normalize="index") * 100
    top_ct = top_ct[[c for c in sent_order if c in top_ct.columns]]
    top_ct.to_csv(TAB_DIR / "sentiment_by_topic_pct.csv")
    top_ct.plot(kind="barh", stacked=True, ax=axes[1], color=[sent_palette[c] for c in top_ct.columns])
    axes[1].set_title("Sentiment Breakdown Across telebirr Service Topics", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Share of Comments (%)")
    axes[1].set_ylabel("")
    axes[1].legend(title="Sentiment", loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "sentiment_by_year_and_topic.png", dpi=220)
    plt.close()

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    metric_cols = [
        ("Silhouette_Score", "Silhouette Score (↑ better)"),
        ("Davies_Bouldin_Index", "Davies-Bouldin Index (↓ better)"),
        ("Calinski_Harabasz_Index", "Calinski-Harabasz Index (↑ better)"),
        ("Runtime_Seconds", "Runtime in Seconds (↓ faster)"),
    ]
    for ax, (mcol, mtitle) in zip(axes, metric_cols):
        sns.barplot(data=metrics_df, x="Algorithm", y=mcol, ax=ax, palette="Set2", hue="Algorithm", legend=False)
        ax.set_title(mtitle, fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=15)
        for p in ax.patches:
            val = p.get_height()
            ax.annotate(f"{val:.3f}" if val < 10 else f"{val:.1f}", (p.get_x() + p.get_width() / 2.0, val),
                        ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "algorithm_internal_metrics.png", dpi=220)
    plt.close()


if __name__ == "__main__":
    main()
