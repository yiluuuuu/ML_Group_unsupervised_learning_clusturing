"""Interactive Streamlit Dashboard for Unsupervised Sentiment Analysis of Ethio Telecom (telebirr)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, normalize

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

import importlib  # noqa: E402

prep_mod = importlib.import_module("02_preprocess_and_eda")
clust_mod = importlib.import_module("03_clustering_and_evaluation")

DATA_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "outputs" / "figures"
TAB_DIR = BASE_DIR / "outputs" / "tables"

st.set_page_config(
    page_title="Ethio Telecom (telebirr) — Unsupervised Sentiment Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

SENTIMENT_COLORS = {"Positive": "#2ca02c", "Neutral": "#1f77b4", "Negative": "#d62728"}


@st.cache_data
def load_artifacts():
    df = pd.read_csv(DATA_DIR / "telebirr_clustered.csv")
    master = pd.read_csv(TAB_DIR / "master_algorithm_comparison.csv")
    prep_stats = json.loads((TAB_DIR / "preprocessing_summary.json").read_text(encoding="utf-8"))
    analysis = json.loads((TAB_DIR / "clustering_analysis.json").read_text(encoding="utf-8"))
    ext_summary = json.loads((TAB_DIR / "external_validation_summary.json").read_text(encoding="utf-8"))
    mismatches = pd.read_csv(TAB_DIR / "validation_mismatches.csv")
    plat_pct = pd.read_csv(TAB_DIR / "sentiment_by_platform_pct.csv")
    yr_pct = pd.read_csv(TAB_DIR / "sentiment_by_year_pct.csv")
    topic_pct = pd.read_csv(TAB_DIR / "sentiment_by_topic_pct.csv")
    return df, master, prep_stats, analysis, ext_summary, mismatches, plat_pct, yr_pct, topic_pct


@st.cache_resource
def build_live_predictor(df: pd.DataFrame):
    """Fit the exact unsupervised TF-IDF + LSA + handcrafted indicator + K-Means model for live comment inference."""
    feats = []
    pos_scores, neg_scores = [], []
    for disp, proc in zip(df["clean_text"].fillna(""), df["processed_text"].fillna("")):
        toks = proc.split()
        n_tok = max(len(toks), 1)
        pos_hits = sum(1 for t in toks if t in clust_mod.POS_WORDS)
        neg_hits = sum(1 for t in toks if t in clust_mod.NEG_WORDS)
        negation_hits = sum(1 for t in toks if t in clust_mod.NEGATION_WORDS)
        negated_pos = sum(
            1 for i in range(len(toks) - 1) if toks[i] in clust_mod.NEGATION_WORDS and toks[i + 1] in clust_mod.POS_WORDS
        )
        eff_pos = max(0, pos_hits - negated_pos)
        eff_neg = neg_hits + negated_pos + (0.6 * negation_hits if pos_hits == 0 else 0.0)
        inq_hits = sum(1 for t in toks if t in clust_mod.INQUIRY_WORDS) + (1.0 if "?" in disp else 0.0)
        excl = min(disp.count("!"), 3) / 3.0

        pos_ratio = eff_pos / (n_tok ** 0.5)
        neg_ratio = eff_neg / (n_tok ** 0.5)
        inq_ratio = inq_hits / (n_tok ** 0.5)
        net_pol = pos_ratio - neg_ratio
        has_pol = 1.0 if (eff_pos + eff_neg) > 0 else 0.0
        feats.append([pos_ratio, neg_ratio, net_pol, inq_ratio, has_pol, excl])
        pos_scores.append(eff_pos)
        neg_scores.append(eff_neg)

    scaler = StandardScaler().fit(np.array(feats, dtype=np.float32))
    X_lex = scaler.transform(np.array(feats, dtype=np.float32))

    vec = TfidfVectorizer(min_df=3, max_df=0.85, ngram_range=(1, 2), sublinear_tf=True, max_features=8000)
    X_tfidf = vec.fit_transform(df["processed_text"].fillna(""))

    svd = TruncatedSVD(n_components=20, random_state=42)
    X_svd = normalize(svd.fit_transform(X_tfidf), norm="l2")

    X_comb = normalize(np.hstack([0.35 * X_svd, 0.65 * normalize(X_lex, norm="l2")]), norm="l2")

    km = KMeans(n_clusters=3, random_state=42, n_init=25).fit(X_comb)
    cue_df = pd.DataFrame({"pos_cue": pos_scores, "neg_cue": neg_scores, "inq_cue": np.zeros(len(df))})
    mapping, _ = clust_mod.map_clusters_to_sentiments(km.labels_, cue_df)
    return scaler, vec, svd, km, mapping


def predict_single_comment(raw_text: str, scaler, vec, svd, km, mapping):
    clean_disp, proc = prep_mod.preprocess_text(raw_text)
    lang = prep_mod.identify_language(clean_disp)
    toks = proc.split()
    n_tok = max(len(toks), 1)

    pos_hits = sum(1 for t in toks if t in clust_mod.POS_WORDS)
    neg_hits = sum(1 for t in toks if t in clust_mod.NEG_WORDS)
    negation_hits = sum(1 for t in toks if t in clust_mod.NEGATION_WORDS)
    negated_pos = sum(
        1 for i in range(len(toks) - 1) if toks[i] in clust_mod.NEGATION_WORDS and toks[i + 1] in clust_mod.POS_WORDS
    )
    eff_pos = max(0, pos_hits - negated_pos)
    eff_neg = neg_hits + negated_pos + (0.6 * negation_hits if pos_hits == 0 else 0.0)
    inq_hits = sum(1 for t in toks if t in clust_mod.INQUIRY_WORDS) + (1.0 if "?" in clean_disp else 0.0)
    excl = min(clean_disp.count("!"), 3) / 3.0

    pos_ratio = eff_pos / (n_tok ** 0.5)
    neg_ratio = eff_neg / (n_tok ** 0.5)
    inq_ratio = inq_hits / (n_tok ** 0.5)
    net_pol = pos_ratio - neg_ratio
    has_pol = 1.0 if (eff_pos + eff_neg) > 0 else 0.0

    x_lex = scaler.transform(np.array([[pos_ratio, neg_ratio, net_pol, inq_ratio, has_pol, excl]], dtype=np.float32))
    x_tfidf = vec.transform([proc])
    x_svd = normalize(svd.transform(x_tfidf), norm="l2")
    x_comb = normalize(np.hstack([0.35 * x_svd, 0.65 * normalize(x_lex, norm="l2")]), norm="l2")

    dists = np.linalg.norm(km.cluster_centers_ - x_comb, axis=1)
    pred_cid = int(np.argmin(dists))
    pred_sent = mapping[pred_cid]
    dist_by_sent = {mapping[i]: float(dists[i]) for i in range(3)}
    return {
        "clean_text": clean_disp,
        "processed_text": proc,
        "language": lang,
        "eff_pos": eff_pos,
        "eff_neg": eff_neg,
        "inq_hits": inq_hits,
        "predicted_sentiment": pred_sent,
        "distances": dist_by_sent,
    }


def main() -> None:
    df, master, prep_stats, analysis, ext_summary, mismatches, plat_pct, yr_pct, topic_pct = load_artifacts()

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Section",
        [
            "1. Overview & Dataset Audit",
            "2. Algorithm Comparison",
            "3. Cluster Explorer & Visuals",
            "4. Platform, Time & Topic Insights",
            "5. Live Comment Predictor",
            "6. Error Analysis & Limitations",
        ],
    )
    st.sidebar.markdown("---")
    st.sidebar.subheader("Group Members")
    st.sidebar.markdown(
        "1. **Yilkal Bewuketu**\n"
        "2. **Yonatan Alebachew**\n"
        "3. **Zelalem Mengistu**\n"
        "4. **Worku Mengesah**\n\n"
        "*Instructor: Dr. Fantahun*"
    )
    st.sidebar.markdown("---")
    st.sidebar.info(
        "**Institution:** Ethio Telecom (telebirr)\n\n"
        f"**Raw Comments:** {prep_stats['raw_total']:,}\n\n"
        f"**Audited Relevant:** {prep_stats['cleaned_total']:,}\n\n"
        "**Algorithms:** K-Means, K-Medoids (`KMedoidsPAM`), Agglomerative (Ward)"
    )

    st.title("Ethio Telecom (telebirr) — Unsupervised Sentiment Analysis")
    st.caption(
        "Machine Learning Assignment-2 | Instructor: Dr. Fantahun | "
        "Group Members: Yilkal Bewuketu, Yonatan Alebachew, Zelalem Mengistu, Worku Mengesah"
    )
    with st.expander("Group Members & Project Team", expanded=(page == "1. Overview & Dataset Audit")):
        g1, g2, g3, g4 = st.columns(4)
        g1.markdown("**1.** Yilkal Bewuketu")
        g2.markdown("**2.** Yonatan Alebachew")
        g3.markdown("**3.** Zelalem Mengistu")
        g4.markdown("**4.** Worku Mengesah")

    if page == "1. Overview & Dataset Audit":
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw Comments Collected", f"{prep_stats['raw_total']:,}")
        c2.metric("Audited Relevant Comments", f"{prep_stats['cleaned_total']:,}", "+404 above 5k min")
        c3.metric("Platforms Covered", "3", "Play, YouTube, App Store")
        c4.metric("Languages Identified", f"{len(prep_stats['by_language'])}", "EN, AM, OM, Mixed")

        st.subheader("Relevance Audit Funnel (Enforcing Single-Institution Evaluation Focus)")
        funnel_df = pd.DataFrame(
            [
                {"Stage": "Raw Collected", "Count": prep_stats["raw_total"]},
                {"Stage": "After Official Support Removal (-128)", "Count": 12382},
                {"Stage": "After Noise/Smash/<2w Removal (-3,904)", "Count": 8478},
                {"Stage": "After YouTube Content/Meta Audit (-1,468)", "Count": 7010},
                {"Stage": "After Store Name/Non-Opinion Audit (-369)", "Count": 6641},
                {"Stage": "Final Deduplicated Dataset (-1,237)", "Count": prep_stats["cleaned_total"]},
            ]
        )
        fig_funnel = px.bar(
            funnel_df,
            x="Count",
            y="Stage",
            orientation="h",
            text="Count",
            color="Count",
            color_continuous_scale="Tealgrn",
        )
        fig_funnel.update_layout(yaxis=dict(autorange="reversed"), height=340, showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig_funnel, width="stretch")

        col_a, col_b = st.columns(2)
        with col_a:
            plat_df = pd.DataFrame(list(prep_stats["by_platform"].items()), columns=["Platform", "Comments"])
            fig_p = px.pie(plat_df, names="Platform", values="Comments", title="Audited Comments by Source Platform", hole=0.4)
            st.plotly_chart(fig_p, width="stretch")
        with col_b:
            lang_df = pd.DataFrame(list(prep_stats["by_language"].items()), columns=["Language", "Comments"])
            fig_l = px.bar(lang_df, x="Comments", y="Language", orientation="h", title="Detected Language Breakdown", text="Comments")
            fig_l.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_l, width="stretch")

        st.subheader("Interactive Audited Dataset Explorer")
        f1, f2, f3 = st.columns(3)
        sel_plat = f1.multiselect("Filter Platform", sorted(df["source_platform"].unique()), default=sorted(df["source_platform"].unique()))
        sel_lang = f2.multiselect("Filter Language", sorted(df["detected_language"].unique()), default=sorted(df["detected_language"].unique()))
        search_q = f3.text_input("Search Keyword", "")

        view = df[df["source_platform"].isin(sel_plat) & df["detected_language"].isin(sel_lang)]
        if search_q.strip():
            view = view[view["clean_text"].astype(str).str.contains(search_q.strip(), case=False, na=False)]
        st.write(f"Showing **{len(view):,}** matching comments:")
        st.dataframe(
            view[["comment_id", "source_platform", "channel_or_app", "detected_language", "published_year", "kmeans_sentiment", "clean_text"]].head(200),
            width="stretch",
        )

    elif page == "2. Algorithm Comparison":
        st.subheader("Feature Representation Ablation")
        base = analysis["baseline_pure_tfidf"]
        ab_df = pd.DataFrame(
            [
                {
                    "Representation (K-Means, k=3)": "Pure TF-IDF + LSA (100D)",
                    "Silhouette (↑)": base["silhouette"],
                    "Davies-Bouldin (↓)": base["davies_bouldin"],
                    "Calinski-Harabasz (↑)": base["calinski_harabasz"],
                    "Behavior": "Splits by script/language (Amharic vs. English)",
                },
                {
                    "Representation (K-Means, k=3)": "Hybrid: TF-IDF + LSA (20D, 0.35) + Handcrafted Cues (6D, 0.65)",
                    "Silhouette (↑)": float(master.loc[master["Algorithm"] == "K-Means", "Silhouette_Score"].iloc[0]),
                    "Davies-Bouldin (↓)": float(master.loc[master["Algorithm"] == "K-Means", "Davies_Bouldin_Index"].iloc[0]),
                    "Calinski-Harabasz (↑)": float(master.loc[master["Algorithm"] == "K-Means", "Calinski_Harabasz_Index"].iloc[0]),
                    "Behavior": "Separates Positive, Neutral, and Negative across all languages",
                },
            ]
        )
        st.dataframe(ab_df, width="stretch", hide_index=True)

        st.subheader("Master Evaluation Comparison (N = 5,404 | External Sample n = 200)")
        st.dataframe(master, width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            fig_ext = px.bar(
                master.melt(id_vars="Algorithm", value_vars=["ARI", "NMI", "Accuracy", "Macro_F1"], var_name="Metric", value_name="Score"),
                x="Metric",
                y="Score",
                color="Algorithm",
                barmode="group",
                text_auto=".3f",
                title="External Validation Metrics (n = 200 Audited Reference Comments)",
            )
            fig_ext.update_yaxes(range=[0, 1.0])
            st.plotly_chart(fig_ext, width="stretch")
        with c2:
            fig_int = px.bar(
                master,
                x="Algorithm",
                y="Silhouette_Score",
                color="Algorithm",
                text_auto=".4f",
                title="Internal Silhouette Score (Full Corpus N = 5,404)",
            )
            st.plotly_chart(fig_int, width="stretch")

        st.info(
            "**Why K-Means and K-Medoids share identical 200-sample external metrics:** Across all 5,404 comments, "
            "K-Means and K-Medoids agree on **5,316 / 5,404 (98.37%)** comments and differ on 88 boundary points. "
            "All 200 comments in the validation sample fall inside that consensus region (`200/200` identical predictions), "
            "yielding identical ARI (`0.5395`), NMI (`0.4197`), Accuracy (`77.5%`), and Macro-F1 (`0.6663`)."
        )
        st.image(str(FIG_DIR / "validation_confusion_matrices.png"), caption="Confusion Matrices (200 Audited Reference Comments)", width="stretch")

    elif page == "3. Cluster Explorer & Visuals":
        algo_choice = st.selectbox("Select Clustering Algorithm", ["K-Means", "K-Medoids", "Agglomerative"])
        prof = analysis["algorithms"][algo_choice]["clusters"]
        cols = st.columns(3)
        for col, sent in zip(cols, ["Positive", "Neutral", "Negative"]):
            info = prof[sent]
            with col:
                st.markdown(f"### {sent}: **{info['count']:,}** ({info['percentage']}%)")
                st.write("**Top Terms:** " + ", ".join(f"`{t}`" for t in info["top_terms"][:12]))
                st.write("**Representative Comments:**")
                for rep in info["representative_comments"][:4]:
                    st.markdown(f"> {rep[:220]}")

        st.subheader("Inter-Cluster Centroid Euclidean Distance Matrix")
        cmat = pd.DataFrame(analysis["algorithms"][algo_choice]["centroid_distance_matrix"])
        st.dataframe(cmat, width="stretch")

        st.subheader("PCA, t-SNE, Full-Corpus Dendrogram & Word Clouds")
        st.image(str(FIG_DIR / "clustering_pca_tsne.png"), width="stretch")
        c_d, c_w = st.columns(2)
        c_d.image(str(FIG_DIR / "hierarchical_dendrogram.png"), caption="Full-Corpus Ward Dendrogram (N=5,404, p=30)", width="stretch")
        c_w.image(str(FIG_DIR / "cluster_wordclouds.png"), caption="Cluster Word Clouds (K-Means)", width="stretch")

    elif page == "4. Platform, Time & Topic Insights":
        algo_col = st.selectbox(
            "Group Insights By Algorithm",
            [("K-Means", "kmeans_sentiment"), ("K-Medoids", "kmedoids_sentiment"), ("Agglomerative", "hierarchical_sentiment")],
            format_func=lambda x: x[0],
        )[1]

        plat_live = (pd.crosstab(df["source_platform"], df[algo_col], normalize="index") * 100).reset_index()
        plat_melt = plat_live.melt(id_vars="source_platform", var_name="Sentiment", value_name="Percentage")
        fig_plat = px.bar(
            plat_melt,
            x="source_platform",
            y="Percentage",
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            text_auto=".1f",
            title="Sentiment Distribution by Platform (%)",
        )
        st.plotly_chart(fig_plat, width="stretch")

        col1, col2 = st.columns(2)
        with col1:
            yr_live = (pd.crosstab(df["published_year"].dropna().astype(int), df.loc[df["published_year"].notna(), algo_col], normalize="index") * 100).reset_index()
            yr_melt = yr_live.melt(id_vars="published_year", var_name="Sentiment", value_name="Percentage")
            fig_yr = px.line(
                yr_melt,
                x="published_year",
                y="Percentage",
                color="Sentiment",
                markers=True,
                color_discrete_map=SENTIMENT_COLORS,
                title="Sentiment Evolution Across Publication Years (2021–2026)",
            )
            st.plotly_chart(fig_yr, width="stretch")

        with col2:
            top_live = (pd.crosstab(df["topic_category"], df[algo_col], normalize="index") * 100).reset_index()
            top_melt = top_live.melt(id_vars="topic_category", var_name="Sentiment", value_name="Percentage")
            fig_top = px.bar(
                top_melt,
                y="topic_category",
                x="Percentage",
                color="Sentiment",
                orientation="h",
                color_discrete_map=SENTIMENT_COLORS,
                title="Sentiment Breakdown Across telebirr Service Topics",
            )
            st.plotly_chart(fig_top, width="stretch")

    elif page == "5. Live Comment Predictor":
        st.subheader("Test the Unsupervised Clustering Pipeline on Any Comment")
        st.write(
            "Enter a real or test comment about **Ethio Telecom / telebirr** in English, Amharic, or Afaan Oromoo "
            "to inspect preprocessing, handcrafted sentiment/inquiry cues, and nearest K-Means cluster."
        )
        examples = [
            "The app is fast, reliable and makes paying utility bills super easy!",
            "After the latest update it keeps crashing and does not work on wifi!",
            "በጣም ጥሩ እና ፈጣን አገልግሎት ነው እናመሰግናለን",
            "OTP ቁጥር አይመጣልንም እንዴት ነው ከፋይዳ መታወቂያ ጋር የሚገናኘው?",
            "App baayyee gaarii ta'eedha, tajaajila saffisaa qaba",
        ]
        chosen = st.selectbox("Or pick a sample comment:", ["(Write my own)"] + examples)
        default_txt = "" if chosen == "(Write my own)" else chosen
        user_txt = st.text_area("Comment text:", value=default_txt, height=100)

        if st.button("Analyze & Assign Cluster", type="primary") and user_txt.strip():
            scaler, vec, svd, km, mapping = build_live_predictor(df)
            res = predict_single_comment(user_txt, scaler, vec, svd, km, mapping)
            sent = res["predicted_sentiment"]
            st.success(f"**Assigned Cluster:** {sent}  |  **Detected Language:** {res['language']}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Positive Lexical Cues", res["eff_pos"])
            m2.metric("Negative / Negated Cues", f"{res['eff_neg']:.1f}")
            m3.metric("Inquiry / Question Cues", f"{res['inq_hits']:.1f}")
            st.write("**Normalized Clean Text:**", res["clean_text"])
            st.write("**Preprocessed Tokens:**", f"`{res['processed_text']}`")

            dist_df = pd.DataFrame(
                [{"Cluster": k, "Euclidean Distance to Centroid": round(v, 4)} for k, v in res["distances"].items()]
            ).sort_values("Euclidean Distance to Centroid")
            st.dataframe(dist_df, width="stretch", hide_index=True)

    elif page == "6. Error Analysis & Limitations":
        st.subheader("Validation Disagreements & Limitations of Unsupervised Sentiment Analysis")
        st.warning(
            "**Annotation Provenance Note:** The 200 reference sentiment labels (`118 Positive`, `62 Negative`, `20 Neutral`) "
            "were verified directly against raw `comment_text` during project audit (`manual_annotation_sample.csv`). "
            "A blind sheet (`annotation_blind_200.csv`) is included for independent human sign-off."
        )
        st.markdown(
            """
            1. **Sarcasm & Irony:** Sarcastic praise (`"phenomenal digital wallet... mere 21% service charge"`) tricks lexical cues.
            2. **Mixed Sentiments:** Reviews combining strong praise and harsh complaints (`"best mobile apps, but transaction fees are nothing short of robbery"`) pull centroids.
            3. **Multilingual & Low-Resource Variants:** Code-switched or unspaced Amharic/Oromo tokens (`"Kaxam meqe ap"`, `"ጥሩመተግበርያነው"`) miss fixed vocabularies.
            4. **Context-Dependent Expressions:** Policy/religious objections (`Riba` interest, `"way use only mobile data"`) lack generic negative keywords.
            """
        )
        st.write(f"**Observed K-Means Mismatches on 200 Audited Comments ({len(mismatches)}/200):**")
        st.dataframe(mismatches, width="stretch")


if __name__ == "__main__":
    main()
