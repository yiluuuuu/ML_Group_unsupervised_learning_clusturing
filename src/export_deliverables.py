"""Export ANALYSIS_REPORT.md and DATA_COLLECTION_DOC.md to styled PDFs,
and generate a 14-slide PowerPoint presentation (.pptx) with embedded charts.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import markdown
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
from weasyprint import HTML

BASE_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = BASE_DIR / "outputs" / "figures"
TAB_DIR = BASE_DIR / "outputs" / "tables"

PDF_CSS = """
@page {
    size: A4;
    margin: 18mm 16mm 18mm 16mm;
    @bottom-right {
        content: "Page " counter(page) " of " counter(pages);
        font-size: 9pt;
        color: #555;
    }
}
body {
    font-family: "DejaVu Sans", "Noto Sans Ethiopic", "Abyssinica SIL", Arial, sans-serif;
    font-size: 10pt;
    line-height: 1.48;
    color: #1e293b;
}
h1 {
    color: #0b3c5d;
    font-size: 18pt;
    border-bottom: 2.5px solid #0b3c5d;
    padding-bottom: 6px;
    margin-top: 0;
}
h2 {
    color: #12547d;
    font-size: 13pt;
    margin-top: 18px;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 3px;
    page-break-after: avoid;
}
h3 {
    color: #1d7874;
    font-size: 11pt;
    margin-top: 12px;
    page-break-after: avoid;
}
table {
    border-collapse: collapse;
    width: 100%;
    margin: 10px 0 14px 0;
    font-size: 7.8pt;
    page-break-inside: avoid;
}
th, td {
    border: 1px solid #cbd5e1;
    padding: 4px 5px;
    text-align: left;
    word-wrap: break-word;
}
th {
    background-color: #0b3c5d;
    color: #ffffff;
    font-weight: bold;
}
tr:nth-child(even) td {
    background-color: #f8fafc;
}
code {
    background-color: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    font-size: 8.8pt;
    font-family: "DejaVu Sans Mono", monospace;
}
img {
    display: block;
    max-width: 100%;
    max-height: 115mm;
    margin: 10px auto;
    border: 1px solid #e2e8f0;
    page-break-inside: avoid;
}
blockquote {
    border-left: 3px solid #1d7874;
    padding-left: 10px;
    color: #334155;
    margin: 8px 0;
}
ul, ol {
    margin: 6px 0 10px 18px;
}
"""


def md_to_pdf(md_path: Path, pdf_path: Path, subtitle: str) -> None:
    """Convert a Markdown document to a styled PDF using markdown + WeasyPrint."""
    raw_md = md_path.read_text(encoding="utf-8")
    # Ensure file:// links to figures work as relative/absolute local paths for WeasyPrint
    raw_md = raw_md.replace(f"file://{BASE_DIR}/", "")
    # Clean inline LaTeX math for HTML rendering
    raw_md = raw_md.replace(r"\cdot", "·")
    raw_md = re.sub(r"\$([^$]+)\$", r"<i>\1</i>", raw_md)
    raw_md = raw_md.replace("N^2", "N<sup>2</sup>")
    # Ensure Markdown list items following a paragraph/colon have a preceding blank line
    raw_md = re.sub(r"([^\n])\n([*-] |\d+\. )", r"\1\n\n\2", raw_md)

    html_body = markdown.markdown(raw_md, extensions=["tables", "fenced_code", "sane_lists"])
    header_html = (
        f'<div style="font-size:8.5pt;color:#64748b;margin-bottom:8px;">'
        f"Machine Learning Assignment-2 &bull; Ethio Telecom (telebirr) &bull; {subtitle}"
        f"</div>"
    )
    full_html = (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<style>{PDF_CSS}</style></head><body>{header_html}{html_body}</body></html>"
    )
    HTML(string=full_html, base_url=str(BASE_DIR)).write_pdf(str(pdf_path))
    print(f"Exported {pdf_path.name} ({pdf_path.stat().st_size // 1024} KB)")


def build_pptx(out_pptx: Path) -> None:
    """Create a 14-slide 16:9 PowerPoint presentation with verified metrics and charts."""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    NAVY = RGBColor(11, 60, 93)
    TEAL = RGBColor(29, 120, 116)
    DARK = RGBColor(30, 41, 59)
    MUTED = RGBColor(100, 116, 139)
    LIGHT_BG = RGBColor(248, 250, 252)
    WHITE = RGBColor(255, 255, 255)
    ACCENT = RGBColor(217, 119, 6)

    def add_header(slide, title: str, subtitle: str = "", page_num: int = 1):
        # Top header bar
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
        bar.fill.solid()
        bar.fill.fore_color.rgb = NAVY
        bar.line.fill.background()

        tf = slide.shapes.add_textbox(Inches(0.55), Inches(0.15), Inches(11.8), Inches(0.55)).text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(24)
        p.font.bold = True
        p.font.color.rgb = WHITE

        if subtitle:
            tf2 = slide.shapes.add_textbox(Inches(0.55), Inches(0.65), Inches(11.8), Inches(0.32)).text_frame
            p2 = tf2.paragraphs[0]
            p2.text = subtitle
            p2.font.size = Pt(13)
            p2.font.color.rgb = RGBColor(203, 213, 225)

        # Footer
        ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.1), Inches(12.2), Inches(0.3)).text_frame
        fp = ft.paragraphs[0]
        fp.text = f"Ethio Telecom (telebirr) — Unsupervised Sentiment Analysis   |   Slide {page_num} of 14"
        fp.font.size = Pt(10)
        fp.font.color.rgb = MUTED
        fp.alignment = PP_ALIGN.RIGHT

    def add_bullets(slide, left, top, width, height, items: list[tuple[str, str]], font_size: int = 15):
        box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        tf = box.text_frame
        tf.word_wrap = True
        for i, (lead, body) in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(10)
            r1 = p.add_run()
            r1.text = f"▪  {lead} " if lead else "▪  "
            r1.font.bold = True
            r1.font.size = Pt(font_size)
            r1.font.color.rgb = NAVY if lead else DARK
            if body:
                r2 = p.add_run()
                r2.text = body
                r2.font.size = Pt(font_size)
                r2.font.color.rgb = DARK

    def add_table(slide, left, top, width, height, headers: list[str], rows: list[list[str]], font_size: int = 12):
        shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
        tbl = shape.table
        for c_idx, h in enumerate(headers):
            cell = tbl.cell(0, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY
            p = cell.text_frame.paragraphs[0]
            p.text = h
            p.font.bold = True
            p.font.size = Pt(font_size)
            p.font.color.rgb = WHITE
        for r_idx, row in enumerate(rows, 1):
            for c_idx, val in enumerate(row):
                cell = tbl.cell(r_idx, c_idx)
                cell.fill.solid()
                cell.fill.fore_color.rgb = LIGHT_BG if r_idx % 2 == 0 else WHITE
                p = cell.text_frame.paragraphs[0]
                p.text = str(val)
                p.font.size = Pt(font_size)
                p.font.color.rgb = DARK

    # Load verified stats
    prep = json.loads((TAB_DIR / "preprocessing_summary.json").read_text(encoding="utf-8"))
    master = pd.read_csv(TAB_DIR / "master_algorithm_comparison.csv")
    analysis = json.loads((TAB_DIR / "clustering_analysis.json").read_text(encoding="utf-8"))

    # --- Slide 1: Title Slide ---
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    accent_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.5), Inches(0.14), Inches(4.2))
    accent_bar.fill.solid()
    accent_bar.fill.fore_color.rgb = TEAL
    accent_bar.line.fill.background()

    t1 = s1.shapes.add_textbox(Inches(1.2), Inches(1.55), Inches(11.2), Inches(2.2)).text_frame
    t1.word_wrap = True
    p = t1.paragraphs[0]
    p.text = "Unsupervised Sentiment Analysis of Ethiopian Social Media Comments on Ethio Telecom (telebirr)"
    p.font.size = Pt(34)
    p.font.bold = True
    p.font.color.rgb = WHITE

    t2 = s1.shapes.add_textbox(Inches(1.2), Inches(3.85), Inches(11.0), Inches(1.8)).text_frame
    t2.word_wrap = True
    p2 = t2.paragraphs[0]
    p2.text = "Comparing K-Means, K-Medoids (KMedoidsPAM), and Agglomerative Hierarchical Clustering (k = 3)"
    p2.font.size = Pt(20)
    p2.font.color.rgb = RGBColor(167, 243, 208)

    p3 = t2.add_paragraph()
    p3.space_before = Pt(18)
    p3.text = "Machine Learning Assignment-2  |  Instructor: Dr. Fantahun  |  Ethio Telecom (telebirr) — 5,404 Audited Comments"
    p3.font.size = Pt(14)
    p3.font.color.rgb = RGBColor(203, 213, 225)

    p4 = t2.add_paragraph()
    p4.space_before = Pt(14)
    p4.text = "Group Members:  1. Yilkal Bewuketu   |   2. Yonatan Alebachew   |   3. Zelalem Mengistu   |   4. Worku Mengesah"
    p4.font.size = Pt(15)
    p4.font.bold = True
    p4.font.color.rgb = WHITE

    # --- Slide 2: Project Objectives & Single-Institution Scope ---
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "1. Project Objectives & Instructor Scope", "Strict single-institution relevance requirement (Dr. Fantahun)", 2)
    add_bullets(s2, 0.7, 1.35, 11.9, 5.4, [
        ("Single Institution:", "All collected comments exclusively evaluate Ethio Telecom's telebirr digital financial platform (telebirr SuperApp, telebirr, telebirr Remit, telebirr partner)."),
        ("Institutional Evaluation Focus:", "Retains opinions about service reliability, fees, OTP/login, Fayda Digital ID KYC, loan services (Mala/Sanduq), and customer support."),
        ("Content-Response Exclusion:", "YouTube comments merely reacting to video presentations, tutorials, coding demos, hosts/presenters, 10GB giveaways, or unrelated events were audited and excluded."),
        ("Three-Class Unsupervised Goal:", "Group comments into Positive, Neutral, and Negative clusters (k = 3) using K-Means, K-Medoids, and Agglomerative Hierarchical Clustering without using app-store star ratings or pre-labeled training data."),
    ], font_size=17)

    # --- Slide 3: Multi-Platform Data Collection ---
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "2. Multi-Platform Data Collection (12,510 Raw Comments)", "Collected across 3 distinct platforms (May 2021 – December 2026)", 3)
    add_table(s3, 0.6, 1.35, 12.1, 2.7,
        ["Platform", "Channels / Apps", "Collection Method", "Raw Count", "Audited Kept"],
        [
            ["Google Play Store", "telebirr SuperApp (cn.tydic.ethiopay)", "google-play-scraper (en/et, am/et, en/us)", "8,874", "4,770"],
            ["YouTube", "@telebirr_et, @Ethio_telecom, telebirr videos", "yt-dlp (getcomments=True) + strict eval audit", "3,410", "410"],
            ["Apple App Store", "telebirr, telebirr Remit, telebirr partner", "iTunes RSS Customer Reviews API (14 storefronts)", "226", "224"],
            ["Total", "3 Platforms / 7 Channels", "Preserved raw CSV + audited cleaned CSV", "12,510", "5,404"],
        ], font_size=13)
    add_bullets(s3, 0.7, 4.35, 11.9, 2.5, [
        ("Original Raw Dataset Preserved:", "All 12,510 raw rows remain untouched in data/raw/telebirr_raw_combined.csv."),
        ("Above 5,000 Threshold:", "After rigorous relevance filtering and deduplication, 5,404 genuine evaluative comments remain."),
        ("Schema Recorded:", "comment_id, comment_text, published_at, source_platform, channel_or_app, post_or_video_id, post_title, source_url, collected_at."),
    ], font_size=15)

    # --- Slide 4: Relevance Audit & Dataset Breakdown ---
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "3. Relevance Audit & Multilingual Breakdown (N = 5,404)", "Step-by-step removal of irrelevant, non-opinion, and duplicate records", 4)
    add_table(s4, 0.55, 1.3, 5.7, 3.6,
        ["Audit Stage", "Removed", "Remaining"],
        [
            ["Raw Collected Dataset", "—", "12,510"],
            ["1. Official Agent Replies", "128", "12,382"],
            ["2. Noise / Smash / Spam / <2w", "3,904", "8,478"],
            ["3. YT Content / Giveaway / Q&A", "1,468", "7,010"],
            ["4. Store Person Names / Non-Op", "369", "6,641"],
            ["5. Exact Normalized Duplicates", "1,237", "5,404"],
        ], font_size=12)
    s4.shapes.add_picture(str(FIG_DIR / "eda_platform_language.png"), Inches(6.45), Inches(1.25), width=Inches(6.4))
    add_bullets(s4, 0.55, 5.15, 12.2, 1.8, [
        ("Languages:", "English (4,616 | 85.4%), Amharic Ge'ez (496 | 9.2%), Other/Unclassified (169 | 3.1%), Amharic Transliterated (50), Afaan Oromoo (39), Mixed (34)."),
    ], font_size=14)

    # --- Slide 5: Temporal Coverage ---
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "4. Temporal Coverage of Audited Comments (2021–2026)", "Spanning telebirr launch, SuperApp transition, Fayda KYC, and 2026 updates", 5)
    s5.shapes.add_picture(str(FIG_DIR / "eda_yearly_distribution.png"), Inches(0.8), Inches(1.3), width=Inches(7.7))
    add_bullets(s5, 8.75, 1.5, 4.1, 5.0, [
        ("Launch Era (2021–2023):", "Captures early onboarding, OTP, and compatibility complaints."),
        ("SuperApp Expansion (2024–2026):", "Volume surges with MiniApps, Mala/Sanduq digital loans, and Fayda National ID linking."),
        ("Clean Timestamps:", "Publication dates parsed into published_year and published_month for longitudinal sentiment tracking."),
    ], font_size=15)

    # --- Slide 6: Multilingual Preprocessing & Hybrid Representation ---
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "5. Preprocessing & Hybrid Feature Representation", "Why pure TF-IDF fails on multilingual scripts and how we solve it", 6)
    add_bullets(s6, 0.6, 1.3, 6.2, 5.5, [
        ("Normalization:", "NFKC Unicode normalization, zero-width cleanup, curly-apostrophe fix (doesn’t → does not), Ethiopic punctuation removal."),
        ("Amharic & English Rules:", "Amharic Fidel homophone unification (ሐ/ኀ→ሀ, ሠ→ሰ, ዐ→አ), Snowball stemming, negation-preserving stop-words."),
        ("Hybrid Feature Space (X_comb):", "Combines TF-IDF (1–2 grams) + LSA (TruncatedSVD, 20D, weight 0.35) + Handcrafted Sentiment/Negation/Inquiry Indicators (6D, weight 0.65), L2-normalized."),
        ("Product-Name Guard:", "Excludes 'super' (from SuperApp) from positive polarity cues."),
    ], font_size=14)
    add_table(s6, 7.0, 1.55, 5.8, 2.4,
        ["Representation (K-Means, k=3)", "Sil (↑)", "DB (↓)", "CH (↑)"],
        [
            ["Pure TF-IDF + LSA (100D)", "0.0557", "3.6944", "217.5"],
            ["Hybrid TF-IDF + LSA + Cues", "0.4332", "0.9896", "3,555.8"],
        ], font_size=13)
    add_bullets(s6, 7.0, 4.2, 5.8, 2.5, [
        ("Key Ablation Finding:", "Pure TF-IDF + LSA clusters by language/script (Amharic vs. English) rather than sentiment; the hybrid representation increases Silhouette ~7.8x and aligns clusters with polarity."),
    ], font_size=14)

    # --- Slide 7: Three Clustering Algorithms ---
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "6. Clustering Algorithms Implemented (k = 3)", "Fair comparison on the identical L2-normalized feature matrix X_comb", 7)
    add_table(s7, 0.6, 1.4, 12.1, 3.0,
        ["Algorithm", "Objective & Geometry", "Implementation Details", "Positive", "Neutral", "Negative"],
        [
            ["K-Means", "Minimize intra-cluster squared Euclidean inertia", "scikit-learn KMeans (n_init=25, random_state=42)", "2,648 (49.0%)", "1,022 (18.9%)", "1,734 (32.1%)"],
            ["K-Medoids", "Minimize sum of Euclidean distances to real medoids", "Custom KMedoidsPAM (15 Voronoi starts + FastPAM1 swap)", "2,707 (50.1%)", "1,033 (19.1%)", "1,664 (30.8%)"],
            ["Agglomerative", "Minimize Ward variance at each bottom-up merge", "scikit-learn AgglomerativeClustering (ward) + SciPy linkage", "2,370 (43.9%)", "875 (16.2%)", "2,159 (40.0%)"],
        ], font_size=13)
    add_bullets(s7, 0.65, 4.7, 12.0, 2.1, [
        ("Cluster-to-Sentiment Mapping:", "Unlabeled cluster IDs (0, 1, 2) are mapped to Positive, Neutral, and Negative via cluster-mean polarity cue profiles and verified on representative comments and medoids."),
        ("Agreement Across Models:", "K-Means and K-Medoids agree on 5,316 / 5,404 comments (98.37%); K-Means and Agglomerative agree on 4,963 / 5,404 (91.84%)."),
    ], font_size=15)

    # --- Slide 8: Cluster Profiles & Representative Comments ---
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "7. Cluster Interpretation, Top Terms & Real Medoids", "Examining dominant terms and K-Medoids prototype reviews", 8)
    add_bullets(s8, 0.6, 1.3, 6.2, 5.5, [
        ("Positive (43.9%–50.1%):", "Top terms: good, best, nice, thank, easi, fast, love, amaz, በጣም.  Medoid: \"Galatoomi atiis😘\" (Thank you too)."),
        ("Negative (30.8%–40.0%):", "Top terms: not, work, not work, updat, cannot, open, fix, crash.  Medoid: \"In my opinion, Telebirr lacks a lot of things... once filled it cannot be edited...\""),
        ("Neutral / Mixed (16.2%–19.1%):", "Top terms: use, በጣም, interest, new, import, servic, updat.  Medoid: Afaan Oromoo multi-bank feature description."),
        ("Centroid Separation (K-Means):", "Pos↔Neu = 1.4041  |  Pos↔Neg = 1.3139  |  Neu↔Neg = 1.1389."),
    ], font_size=14)
    s8.shapes.add_picture(str(FIG_DIR / "cluster_wordclouds.png"), Inches(6.95), Inches(1.8), width=Inches(5.9))

    # --- Slide 9: Dimensionality Reduction & Dendrogram ---
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "8. Cluster Separation: PCA, t-SNE & Full Dendrogram", "Visualizing cluster geometry and hierarchical sub-structure", 9)
    s9.shapes.add_picture(str(FIG_DIR / "clustering_pca_tsne.png"), Inches(0.45), Inches(1.25), width=Inches(7.3))
    s9.shapes.add_picture(str(FIG_DIR / "hierarchical_dendrogram.png"), Inches(7.9), Inches(1.45), width=Inches(5.0))
    add_bullets(s9, 7.9, 4.75, 5.0, 2.0, [
        ("Visual Separation:", "PCA and t-SNE show clear Positive vs. Negative poles separated by a transitional Neutral band."),
        ("Full-Corpus Dendrogram:", "Built on all 5,404 comments (truncated p=30), showing how sub-issues merge before forming 3 macro clusters."),
    ], font_size=13)

    # --- Slide 10: Cross-Platform, Temporal & Topic Insights ---
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "9. Sentiment Across Platforms, Years & Service Topics", "Actionable insights from K-Means cluster distributions", 10)
    s10.shapes.add_picture(str(FIG_DIR / "sentiment_by_platform.png"), Inches(0.45), Inches(1.25), width=Inches(5.2))
    s10.shapes.add_picture(str(FIG_DIR / "sentiment_by_year_and_topic.png"), Inches(5.8), Inches(1.25), width=Inches(7.1))
    add_bullets(s10, 0.5, 5.0, 12.3, 1.9, [
        ("Platform Contrast:", "Apple App Store is 76.8% Negative (iOS update crashes, Face ID); Google Play is 49.8% Positive; evaluative YouTube is 55.4% Positive."),
        ("Temporal & Topic Trends:", "Negative sentiment fell from 67.9% (2021) / 69.8% (2023) to 18.3%–26.6% (2025–2026). Top pain points: App Updates (79.8% Neg), Fayda KYC (78.4% Neg), Login/OTP/WiFi (65.9% Neg)."),
    ], font_size=13)

    # --- Slide 11: Quantitative Evaluation Comparison ---
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "10. Internal & External Evaluation Comparison", "Metrics across all 5,404 comments + 200 audited reference comments", 11)
    tbl_rows = []
    for _, r in master.iterrows():
        tbl_rows.append([
            r["Algorithm"],
            f"{r['Silhouette_Score']:.4f}",
            f"{r['Davies_Bouldin_Index']:.4f}",
            f"{r['Calinski_Harabasz_Index']:.2f}",
            f"{r['Runtime_Seconds']:.3f}s",
            f"{r['ARI']:.4f}",
            f"{r['NMI']:.4f}",
            f"{r['Accuracy']*100:.1f}%",
            f"{r['Macro_F1']:.4f}",
        ])
    add_table(s11, 0.5, 1.25, 12.3, 2.0,
        ["Algorithm", "Sil (↑)", "DB (↓)", "CH (↑)", "Time (↓)", "ARI (↑)", "NMI (↑)", "Acc (↑)", "Macro-F1"],
        tbl_rows, font_size=12)
    s11.shapes.add_picture(str(FIG_DIR / "algorithm_internal_metrics.png"), Inches(0.5), Inches(3.55), width=Inches(12.3))

    # --- Slide 12: External Validation & Confusion Matrices ---
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "11. External Validation & K-Means vs. K-Medoids Parity", "200 audited reference comments (118 Positive, 62 Negative, 20 Neutral)", 12)
    s12.shapes.add_picture(str(FIG_DIR / "validation_confusion_matrices.png"), Inches(0.55), Inches(1.25), width=Inches(12.2))
    add_bullets(s12, 0.6, 5.1, 12.1, 1.9, [
        ("Why K-Means & K-Medoids Match on the 200 Sample:", "Across all 5,404 comments, K-Means and K-Medoids agree on 5,316 / 5,404 (98.37%), differing on 88 boundary points. All 200 sample rows fall inside the consensus region (200/200 identical predictions), producing identical ARI (0.5395), NMI (0.4197), Accuracy (77.5%), and Macro-F1 (0.6663)."),
        ("Agglomerative Strength & Annotation Provenance:", "Agglomerative achieves 90.3% Negative recall (56/62). Reference labels were audited directly against raw comment_text (with annotation_blind_200.csv provided for human team sign-off)."),
    ], font_size=13)

    # --- Slide 13: Limitations & Error Analysis ---
    s13 = prs.slides.add_slide(blank)
    add_header(s13, "12. Limitations & Error Analysis (45 / 200 Mismatches)", "Real error modes observed in outputs/tables/validation_mismatches.csv", 13)
    add_bullets(s13, 0.65, 1.35, 12.0, 5.4, [
        ("Sarcasm & Irony:", "\"Tele Birr is a phenomenal digital wallet solution!... mere 21% service charge... generous two-month repayment window\" — positive words mask harsh criticism of loan charges."),
        ("Mixed Sentiments:", "\"its one of the best mobile apps, you can get but the transaction fees are nothing short of robbery\" — strong positive + negative clauses pull cluster assignment."),
        ("Multilingual & Low-Resource Variants:", "Short transliterated/unspaced comments (\"Kaxam meqe ap\", \"ጥሩመተግበርያነው\", \"teሌ አወዳቸዋለዉ\") lack fixed lexical coverage and drift toward Neutral."),
        ("Context-Dependent Expressions & Class Skew:", "Religious/policy critiques (\"forbidden... to pay interest (Riba)\", \"way use only mobile data\") lack standard negative keywords; small Neutral support (20/200) lowers Neutral F1 (0.316)."),
    ], font_size=16)

    # --- Slide 14: Conclusions & Recommendations ---
    s14 = prs.slides.add_slide(blank)
    add_header(s14, "13. Conclusions & Recommendations for Ethio Telecom", "Key takeaways from unsupervised analysis of 5,404 telebirr comments", 14)
    add_bullets(s14, 0.65, 1.35, 12.0, 5.4, [
        ("Best Overall Trade-Off — K-Means:", "Highest Silhouette (0.4332) and CH (3,555.75), tied top external alignment (ARI = 0.5395, 77.5%), and 46x faster runtime (0.060s vs. 2.765s) with linear O(Nkd) scalability."),
        ("Best Prototype & Boundary Fit — K-Medoids:", "Lowest Davies-Bouldin (0.9700) and real comment medoids; Agglomerative excels at Negative recall (90.3%) and hierarchy inspection."),
        ("Actionable Product Fixes for telebirr:", "(1) Enable WiFi / fallback OTP login without requiring active SIM data balance; (2) Fix iOS launch crashes and Face ID regressions; (3) Streamline Fayda Digital ID phone-number mismatch recovery."),
        ("Live Demo Ready:", "Execute telebirr_sentiment_clustering.ipynb to walk through all tables, projections, and validation plots."),
    ], font_size=16)

    prs.save(str(out_pptx))
    print(f"Exported {out_pptx.name} ({out_pptx.stat().st_size // 1024} KB)")


def main() -> None:
    md_to_pdf(BASE_DIR / "ANALYSIS_REPORT.md", BASE_DIR / "ANALYSIS_REPORT.pdf", "Technical Analysis Report")
    md_to_pdf(BASE_DIR / "DATA_COLLECTION_DOC.md", BASE_DIR / "DATA_COLLECTION_DOC.pdf", "Data Collection Documentation")
    build_pptx(BASE_DIR / "telebirr_Sentiment_Analysis_Presentation.pptx")


if __name__ == "__main__":
    main()
