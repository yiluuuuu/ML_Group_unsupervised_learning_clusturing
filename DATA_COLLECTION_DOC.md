# Data Collection Documentation — Ethio Telecom (telebirr) Sentiment Dataset

**Instructor:** Dr. Fantahun | **Group Members:** 1. Yilkal Bewuketu, 2. Yonatan Alebachew, 3. Zelalem Mengistu, 4. Worku Mengesah

## 1. Scope and Single-Institution Constraint
In strict compliance with Dr. Fantahun's requirements:
1. **Single Ethiopian Institution:** All data targets **Ethio Telecom**, specifically its **telebirr** digital financial platform (`telebirr SuperApp`, `telebirr`, `telebirr Remit`, and `telebirr partner`).
2. **Institutional Evaluation Focus:** Comments must express opinions, evaluations, or service-experience feedback about **Ethio Telecom / telebirr** itself.
3. **Exclusion of Content-Only Responses:** YouTube comments merely responding to video presentations, tutorials, coding demos, hosts/presenters, channel subscriptions, 10GB giveaways/raffles, holiday greetings, or unrelated events were audited and excluded.

---

## 2. Data Sources and Collection URLs

Comments were independently collected across **three distinct platforms** using publicly accessible endpoints/APIs:

| # | Platform | Channel / App Name | Identifier / URL | Collection Method | Raw Count | Audited Cleaned Count |
|---|----------|--------------------|------------------|-------------------|----------:|----------------------:|
| 1 | **Google Play Store** | `telebirr SuperApp` | [`cn.tydic.ethiopay`](https://play.google.com/store/apps/details?id=cn.tydic.ethiopay) | `google-play-scraper` (`en/et`, `am/et`, `en/us`) | 8,874 | 4,770 |
| 2 | **YouTube** | `telebirr Official (@telebirr_et)` | [youtube.com/@telebirr_et](https://www.youtube.com/@telebirr_et) | `yt-dlp` (`getcomments=True`) + relevance audit | 2,110 | 225 |
| 2 | **YouTube** | `Ethio telecom Official (@Ethio_telecom)` | [youtube.com/@Ethio_telecom](https://www.youtube.com/@Ethio_telecom) | `yt-dlp` (`getcomments=True`) + relevance audit | 180 | 40 |
| 2 | **YouTube** | `YouTube telebirr Discussions` | YouTube search (`telebirr`, `ቴሌብር`) | `yt-dlp` (`getcomments=True`) + strict evaluation audit | 1,120 | 145 |
| 3 | **Apple App Store** | `telebirr`, `telebirr Remit`, `telebirr partner` | App IDs [`1553601084`](https://apps.apple.com/us/app/id1553601084), [`6642675033`](https://apps.apple.com/us/app/id6642675033), [`1553620008`](https://apps.apple.com/us/app/id1553620008) | Public iTunes Customer Reviews RSS JSON API (14 storefronts) | 226 | 224 |
| **Total** | **3 Platforms** | **7 Channels / Apps** | — | — | **12,510** | **5,404** |

---

## 3. Collection Period and Temporal Coverage
- **Collection Execution Date:** `2026-12-02` (recorded in `collected_at`).
- **Comment Publication Span:** `2021-05-11` through `2026-12-01`.

---

## 4. Recorded Schema and Unsupervised Policy
Both the preserved raw dataset ([telebirr_raw_combined.csv](file:///home/yilu/Documents/ML_Group/data/raw/telebirr_raw_combined.csv)) and the audited cleaned dataset ([telebirr_cleaned.csv](file:///home/yilu/Documents/ML_Group/data/processed/telebirr_cleaned.csv)) record:
- `comment_id`, `comment_text`, `published_at`, `source_platform`, `channel_or_app`, `post_or_video_id`, `post_title`, `source_url`, `collected_at` (plus `clean_text`, `processed_text`, `detected_language`, `published_year`, and `published_month` in the cleaned CSV).

**Unsupervised & Annotation Integrity Policy:**
- No app-store star ratings or pre-existing labeled datasets are used for clustering.
- For external validation (ARI/NMI), a 200-comment stratified sample ([manual_annotation_sample.csv](file:///home/yilu/Documents/ML_Group/data/processed/manual_annotation_sample.csv)) carries reference labels verified against raw `comment_text` during project audit; a blind copy ([annotation_blind_200.csv](file:///home/yilu/Documents/ML_Group/data/processed/annotation_blind_200.csv)) is also saved so the student/group can record or sign off on independent human labels.

---

## 5. Relevance Audit and Filtering Summary
Implemented in [02_preprocess_and_eda.py](file:///home/yilu/Documents/ML_Group/src/02_preprocess_and_eda.py):

| Filtering Stage | Removed Count | Remaining Count | Purpose |
|---|---:|---:|---|
| Raw Collected Dataset | — | **12,510** | Preserved completely untouched in `data/raw/` |
| 1. Official Customer-Support Replies | 128 | 12,382 | Removes Ethio Telecom agent replies (`Dear/Daer <name>`, `ውድ/ዉድ ደንበኛችን`, `ሰላም <name>፤`, `^Kb`, `894/127`) |
| 2. Noise, Empty, Keyboard Smash, Foreign Spam, CV Bios, `< 2` Words | 3,904 | 8,478 | Removes emoji-only, URL-only, keyboard smashes, PUA/foreign spam, phone codes, CV bios, and `< 2`-word fragments |
| 3. YouTube Content-Response & Non-Evaluative Audit | 1,468 | 7,010 | Excludes video/tutorial/coding/presenter responses, 10GB giveaway/subscribe comments, greetings, non-telebirr event comments, and non-evaluative Q&A |
| 4. Google Play / App Store Person Names & Non-Opinion Fragments | 369 | 6,641 | Removes short `<= 4`-word person names (`Asnake Ayele Bultumo`, etc.) and non-opinion fragments |
| 5. Exact Normalized Deduplication | 1,237 | **5,404** | Removes repeated identical strings across reviews/comments |

### Language Breakdown of the 5,404 Audited Comments
- **English:** 4,616 (85.4%)
- **Amharic (Ge'ez script):** 496 (9.2%)
- **Other / Unclassified:** 169 (3.1%)
- **Amharic (Transliterated Latin):** 50 (0.9%)
- **Afaan Oromoo:** 39 (0.7%)
- **Mixed (Amharic-English):** 34 (0.6%)
