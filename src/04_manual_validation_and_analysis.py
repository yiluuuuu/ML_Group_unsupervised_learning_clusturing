"""External validation against 200 audited reference comments.

NOTE ON ANNOTATION PROVENANCE:
The 200 reference sentiment labels were verified directly against the original raw
comment_text during the project audit (assistant-assisted reference audit). We store a
clean blind sheet (annotation_blind_200.csv) alongside manual_annotation_sample.csv so
independent human student/group annotation can be recorded or cross-checked directly.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    confusion_matrix,
    f1_score,
    normalized_mutual_info_score,
)

BASE_DIR = Path(__file__).resolve().parent.parent
CLUSTERED_PATH = BASE_DIR / "data" / "processed" / "telebirr_clustered.csv"
AUDIT_PATH = BASE_DIR / "data" / "processed" / "annotation_audit_200.csv"
OUT_ANNOT_PATH = BASE_DIR / "data" / "processed" / "manual_annotation_sample.csv"
OUT_BLIND_PATH = BASE_DIR / "data" / "processed" / "annotation_blind_200.csv"
FIG_DIR = BASE_DIR / "outputs" / "figures"
TAB_DIR = BASE_DIR / "outputs" / "tables"

# Verified labels for the 36 replacement rows audited against original comment_text
VERIFIED_UPDATES: dict[str, str] = {
    "gp_7f408127-6005-4643-891f-945ac05a8828": "Positive",
    "gp_160796c8-4f9b-496a-95b3-abe4f9ad31f0": "Neutral",
    "gp_42b71018-b14e-4e34-a811-7e7da7f84907": "Neutral",
    "gp_bd405490-f568-43d0-8468-1989a8c4cb39": "Negative",
    "gp_3a9b7e6c-0022-4e26-8fed-288c70e240f7": "Positive",
    "gp_d13d5d33-820c-400d-8201-0c604448f012": "Positive",
    "gp_4f32f5af-0794-430e-b3b8-492b9845a373": "Positive",
    "gp_5d36099a-cbbf-4799-a997-feddfe92cb08": "Positive",
    "gp_1c91f1a0-b624-457a-9342-b7c1fb2568fd": "Negative",
    "gp_878c13e6-bde9-4da0-b642-2b06008bd1eb": "Positive",
    "gp_ae326d7a-4622-4160-994e-7660d2399fb7": "Positive",
    "gp_1954e953-e803-470b-8c6d-e76d553d7556": "Positive",
    "gp_cee2cb31-98d2-403d-93b3-a6e0276288b6": "Positive",
    "gp_9b8525dd-5749-4944-98d6-e353e5d497d1": "Positive",
    "gp_21c5e035-0718-4e60-905b-e405715c972d": "Positive",
    "gp_e1cfc932-5910-4538-872c-2eee701c8a19": "Positive",
    "gp_39188909-94a0-42ec-a655-1ce65eeb604d": "Negative",
    "gp_58addf12-d729-4eca-9bff-f853b3382394": "Positive",
    "yt_UgyGvnnrAY-JXn8N1RR4AaABAg": "Positive",
    "yt_UgyKlQcYh6p7X9i7xzZ4AaABAg": "Positive",
    "yt_Ugy7mOLjUpLn84NCuvJ4AaABAg": "Neutral",
    "yt_UgysW_qPksupgZqXDmN4AaABAg": "Neutral",
    "yt_UgyOGtkDgdX5hIZvloR4AaABAg": "Positive",
    "yt_UgzF5LmpySAKuT_Vb_N4AaABAg.9vDYqC3Zrsk9vRYvrWynPA": "Neutral",
    "yt_Ugwet7MGGWi1Em_-kyV4AaABAg": "Positive",
    "yt_Ugwc9ydyEYswDj79-vR4AaABAg": "Negative",
    "yt_UgxVhadWzXbitsjplSZ4AaABAg": "Negative",
    "yt_Ugw-H-1CZmSpE_aPwQ54AaABAg": "Positive",
    "yt_Ugx0MQXaLkNwg37lR0x4AaABAg": "Neutral",
    "yt_UgwxXnpaezRuQ8vfYIp4AaABAg": "Positive",
    "yt_Ugy0C48AUMQ5HiveKlV4AaABAg": "Positive",
    "yt_Ugx_COjLkpUSdNr32zZ4AaABAg": "Positive",
    "yt_UgwMcoRDz0Rr6AFKySJ4AaABAg": "Neutral",
    # 3 final YouTube replacements after removing presentation/info-thanks meta rows
    "yt_UgzAn-lm6Z75Zn-FGDd4AaABAg": "Negative",
    "yt_Ugz2eEDIaHYQS8bRo-V4AaABAg": "Positive",
    "yt_Ugx7QGnunas-I0HlVpp4AaABAg": "Positive",
}


def build_audited_sample(clustered: pd.DataFrame) -> pd.DataFrame:
    """Ensure all 200 validation rows exist in the audited cleaned dataset with verified reference labels."""
    audit_df = pd.read_csv(AUDIT_PATH)
    valid_ids = set(clustered["comment_id"])
    surviving = audit_df[audit_df["comment_id"].isin(valid_ids)].copy()

    # Replace the 3 YouTube rows filtered out in final pass
    need = 200 - len(surviving)
    if need > 0:
        repl_ids = [
            "yt_UgzAn-lm6Z75Zn-FGDd4AaABAg",
            "yt_Ugz2eEDIaHYQS8bRo-V4AaABAg",
            "yt_Ugx7QGnunas-I0HlVpp4AaABAg",
        ][:need]
        repl_rows = clustered[clustered["comment_id"].isin(repl_ids)][
            ["comment_id", "source_platform", "channel_or_app", "detected_language", "comment_text", "clean_text"]
        ].copy()
        repl_rows["manual_sentiment"] = "TO_VERIFY"
        surviving = pd.concat([surviving, repl_rows], ignore_index=True)

    surviving["reference_sentiment"] = surviving.apply(
        lambda r: VERIFIED_UPDATES.get(r["comment_id"], r["manual_sentiment"]),
        axis=1,
    )
    assert not (surviving["reference_sentiment"] == "TO_VERIFY").any(), "Unverified rows remain!"
    assert len(surviving) == 200, f"Expected 200 rows, got {len(surviving)}"
    return surviving


def main() -> None:
    clustered = pd.read_csv(CLUSTERED_PATH)
    sample_df = build_audited_sample(clustered)

    # Save blind template for optional independent human re-annotation
    sample_df[["comment_id", "source_platform", "channel_or_app", "detected_language", "comment_text", "clean_text"]].to_csv(
        OUT_BLIND_PATH, index=False
    )

    merged = sample_df[
        ["comment_id", "source_platform", "channel_or_app", "detected_language", "comment_text", "clean_text", "reference_sentiment"]
    ].merge(
        clustered[["comment_id", "kmeans_sentiment", "kmedoids_sentiment", "hierarchical_sentiment", "topic_category"]],
        on="comment_id",
        how="left",
    )
    merged.to_csv(OUT_ANNOT_PATH, index=False)

    y_true = merged["reference_sentiment"].values
    labels_order = ["Positive", "Neutral", "Negative"]

    algos = [
        ("K-Means", "kmeans_sentiment"),
        ("K-Medoids", "kmedoids_sentiment"),
        ("Agglomerative", "hierarchical_sentiment"),
    ]

    eval_rows = []
    detailed = {
        "annotation_provenance": "Audited reference labels verified against raw comment_text (recommended for student/team sign-off)",
        "reference_distribution": pd.Series(y_true).value_counts().to_dict(),
        "algorithms": {},
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (name, col) in zip(axes, algos):
        y_pred = merged[col].values
        ari = float(adjusted_rand_score(y_true, y_pred))
        nmi = float(normalized_mutual_info_score(y_true, y_pred))
        acc = float(accuracy_score(y_true, y_pred))
        mf1 = float(f1_score(y_true, y_pred, average="macro"))

        eval_rows.append(
            {
                "Algorithm": name,
                "ARI": round(ari, 4),
                "NMI": round(nmi, 4),
                "Accuracy": round(acc, 4),
                "Macro_F1": round(mf1, 4),
            }
        )

        rep = classification_report(y_true, y_pred, labels=labels_order, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=labels_order)
        detailed["algorithms"][name] = {
            "ari": round(ari, 4),
            "nmi": round(nmi, 4),
            "accuracy": round(acc, 4),
            "macro_f1": round(mf1, 4),
            "classification_report": rep,
            "confusion_matrix": cm.tolist(),
        }

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels_order,
            yticklabels=labels_order,
            cbar=False,
            ax=ax,
        )
        ax.set_title(f"{name}\nARI={ari:.3f} | NMI={nmi:.3f} | Acc={acc:.1%}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted Cluster")
        ax.set_ylabel("Reference Label")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "validation_confusion_matrices.png", dpi=220)
    plt.close()

    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(TAB_DIR / "external_validation_metrics.csv", index=False)

    internal_df = pd.read_csv(TAB_DIR / "internal_clustering_metrics.csv")
    master_df = internal_df.merge(eval_df, on="Algorithm")
    master_df.to_csv(TAB_DIR / "master_algorithm_comparison.csv", index=False)

    mismatches = merged[merged["reference_sentiment"] != merged["kmeans_sentiment"]][
        ["comment_id", "source_platform", "detected_language", "reference_sentiment", "kmeans_sentiment", "clean_text"]
    ]
    mismatches.to_csv(TAB_DIR / "validation_mismatches.csv", index=False)

    with open(TAB_DIR / "external_validation_summary.json", "w", encoding="utf-8") as f:
        json.dump(detailed, f, indent=2, ensure_ascii=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    melted = eval_df.melt(id_vars="Algorithm", value_vars=["ARI", "NMI", "Accuracy", "Macro_F1"], var_name="Metric", value_name="Score")
    sns.barplot(data=melted, x="Metric", y="Score", hue="Algorithm", ax=ax, palette="Set2")
    ax.set_title("External Validation Against 200 Audited Reference Comments", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.0)
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.annotate(f"{h:.2f}", (p.get_x() + p.get_width() / 2.0, h), ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "external_validation_scores.png", dpi=220)
    plt.close()

    print("=== MASTER COMPARISON TABLE ===")
    print(master_df.to_string(index=False))
    print("\nReference sample distribution:", detailed["reference_distribution"])
    print("Total K-Means mismatches out of 200:", len(mismatches))


if __name__ == "__main__":
    main()
