"""Collect real-world comments about Ethio Telecom's telebirr across three platforms:
1. Google Play Store (official telebirr apps)
2. Apple App Store (official telebirr iOS apps via public RSS API)
3. YouTube (official @telebirr_et, @Ethio_telecom, and telebirr-focused videos)

Outputs raw per-platform CSVs and a combined raw CSV in data/raw/.
"""

from __future__ import annotations

import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import yt_dlp
from google_play_scraper import Sort, reviews

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

COLLECTED_AT = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def collect_google_play(target_count: int = 7500) -> pd.DataFrame:
    """Collect Google Play reviews for official telebirr apps."""
    apps = [
        ("cn.tydic.ethiopay", "telebirr SuperApp"),
    ]
    # Try multiple language/country pairs to capture English, Amharic, and diaspora reviews
    locales = [
        ("en", "et", Sort.NEWEST, target_count),
        ("am", "et", Sort.NEWEST, 2000),
        ("en", "us", Sort.MOST_RELEVANT, 1500),
    ]

    seen_ids: set[str] = set()
    rows: list[dict] = []

    for app_id, app_name in apps:
        for lang, country, sort_by, cap in locales:
            token = None
            fetched_here = 0
            while fetched_here < cap:
                batch_size = min(200, cap - fetched_here)
                try:
                    batch, token = reviews(
                        app_id,
                        lang=lang,
                        country=country,
                        sort=sort_by,
                        count=batch_size,
                        continuation_token=token,
                    )
                except Exception as exc:
                    print(f"[Google Play] Error ({app_id}, {lang}/{country}): {exc}")
                    break

                if not batch:
                    break

                for item in batch:
                    rid = str(item.get("reviewId", ""))
                    content = (item.get("content") or "").strip()
                    if not rid or rid in seen_ids or not content:
                        continue
                    seen_ids.add(rid)
                    at_dt = item.get("at")
                    pub_str = at_dt.strftime("%Y-%m-%d %H:%M:%S") if hasattr(at_dt, "strftime") else str(at_dt or "")
                    rows.append(
                        {
                            "comment_id": f"gp_{rid}",
                            "comment_text": content,
                            "published_at": pub_str,
                            "source_platform": "Google Play",
                            "channel_or_app": app_name,
                            "post_or_video_id": app_id,
                            "post_title": f"{app_name} App Review ({lang}/{country})",
                            "source_url": f"https://play.google.com/store/apps/details?id={app_id}",
                            "collected_at": COLLECTED_AT,
                        }
                    )
                fetched_here += len(batch)
                if token is None:
                    break
                time.sleep(0.15)
            print(f"[Google Play] {app_id} ({lang}/{country}): total unique so far = {len(rows)}")

    df = pd.DataFrame(rows)
    df.to_csv(RAW_DIR / "google_play_raw.csv", index=False)
    print(f"[Google Play] Saved {len(df)} reviews to google_play_raw.csv")
    return df


def collect_apple_appstore() -> pd.DataFrame:
    """Collect Apple App Store reviews for official telebirr iOS apps via RSS feed."""
    apps = [
        ("1553601084", "telebirr"),
        ("6642675033", "telebirr Remit"),
        ("1553620008", "telebirr partner"),
    ]
    storefronts = ["us", "gb", "ae", "ca", "ke", "sa", "au", "de", "fr", "nl", "za", "se", "no", "it"]

    seen_ids: set[str] = set()
    rows: list[dict] = []

    for app_id, app_name in apps:
        for cc in storefronts:
            for page in range(1, 11):
                url = f"https://itunes.apple.com/{cc}/rss/customerreviews/page={page}/id={app_id}/sortby=mostrecent/json"
                try:
                    resp = requests.get(url, timeout=12)
                    if not resp.ok:
                        break
                    entries = resp.json().get("feed", {}).get("entry", [])
                except Exception:
                    break

                revs = [e for e in entries if isinstance(e, dict) and "im:rating" in e]
                if not revs:
                    break

                for entry in revs:
                    rid = str(entry.get("id", {}).get("label", ""))
                    title = (entry.get("title", {}).get("label", "") or "").strip()
                    body = (entry.get("content", {}).get("label", "") or "").strip()
                    text = f"{title}. {body}".strip(". ").strip() if title and title.lower() not in body.lower() else body
                    if not rid or rid in seen_ids or not text:
                        continue
                    seen_ids.add(rid)
                    updated = entry.get("updated", {}).get("label", "")
                    rows.append(
                        {
                            "comment_id": f"apple_{rid}",
                            "comment_text": text,
                            "published_at": updated,
                            "source_platform": "Apple App Store",
                            "channel_or_app": app_name,
                            "post_or_video_id": app_id,
                            "post_title": f"{app_name} iOS Review ({cc.upper()})",
                            "source_url": f"https://apps.apple.com/{cc}/app/id{app_id}",
                            "collected_at": COLLECTED_AT,
                        }
                    )
                time.sleep(0.1)

    df = pd.DataFrame(rows)
    df.to_csv(RAW_DIR / "apple_appstore_raw.csv", index=False)
    print(f"[Apple App Store] Saved {len(df)} reviews to apple_appstore_raw.csv")
    return df


def _list_youtube_videos(target: str, limit: int = 120) -> list[tuple[str, str]]:
    cmd = [
        str(BASE_DIR / ".venv" / "bin" / "yt-dlp"),
        "--flat-playlist",
        "--playlist-end",
        str(limit),
        "--print",
        "%(id)s\t%(title)s",
        target,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    out = []
    for line in proc.stdout.splitlines():
        if "\t" in line:
            vid, title = line.split("\t", 1)
            out.append((vid.strip(), title.strip()))
    return out


def collect_youtube() -> pd.DataFrame:
    """Collect YouTube comments from official telebirr/Ethio Telecom videos and telebirr-focused videos."""
    video_sources: dict[str, tuple[str, str]] = {}

    # 1. Official @telebirr_et channel videos and shorts
    for url, label in [
        ("https://www.youtube.com/@telebirr_et/videos", "telebirr Official (@telebirr_et)"),
        ("https://www.youtube.com/@telebirr_et/shorts", "telebirr Official (@telebirr_et)"),
    ]:
        for vid, title in _list_youtube_videos(url, limit=120):
            video_sources.setdefault(vid, (label, title))

    # 2. Official @Ethio_telecom videos mentioning telebirr
    for vid, title in _list_youtube_videos("https://www.youtube.com/@Ethio_telecom/videos", limit=150):
        t_low = title.lower()
        if "telebirr" in t_low or "ቴሌብር" in title or "superapp" in t_low:
            video_sources.setdefault(vid, ("Ethio telecom Official (@Ethio_telecom)", title))

    # 3. Search for popular telebirr videos (tutorials/reviews/loans where users comment on telebirr)
    for query in ["ytsearch35:telebirr", "ytsearch25:ቴሌብር"]:
        for vid, title in _list_youtube_videos(query, limit=35):
            t_low = title.lower()
            if "telebirr" in t_low or "ቴሌብር" in title or "tele birr" in t_low:
                video_sources.setdefault(vid, ("YouTube telebirr Discussions", title))

    print(f"[YouTube] Extracting comments from {len(video_sources)} candidate videos...")

    ydl_opts = {
        "skip_download": True,
        "getcomments": True,
        "quiet": True,
        "no_warnings": True,
        "ignoreerrors": True,
        "extractor_args": {"youtube": {"max_comments": ["200", "all", "150", "50"]}},
    }

    seen_ids: set[str] = set()
    rows: list[dict] = []

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for idx, (vid, (channel_label, fallback_title)) in enumerate(video_sources.items(), 1):
            url = f"https://www.youtube.com/watch?v={vid}"
            try:
                info = ydl.extract_info(url, download=False)
            except Exception:
                continue
            if not info:
                continue
            title = info.get("title") or fallback_title
            cmts = info.get("comments") or []
            for c in cmts:
                cid = str(c.get("id", ""))
                text = (c.get("text") or "").strip()
                if not cid or cid in seen_ids or not text:
                    continue
                seen_ids.add(cid)
                ts = c.get("timestamp")
                pub_str = (
                    datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                    if isinstance(ts, (int, float))
                    else str(c.get("_time_text") or "")
                )
                rows.append(
                    {
                        "comment_id": f"yt_{cid}",
                        "comment_text": text,
                        "published_at": pub_str,
                        "source_platform": "YouTube",
                        "channel_or_app": channel_label,
                        "post_or_video_id": vid,
                        "post_title": title,
                        "source_url": url,
                        "collected_at": COLLECTED_AT,
                    }
                )
            if idx % 20 == 0:
                print(f"[YouTube] Processed {idx}/{len(video_sources)} videos, comments = {len(rows)}")

    df = pd.DataFrame(rows)
    df.to_csv(RAW_DIR / "youtube_raw.csv", index=False)
    print(f"[YouTube] Saved {len(df)} comments to youtube_raw.csv")
    return df


def main() -> None:
    df_gp = collect_google_play(target_count=7500)
    df_apple = collect_apple_appstore()
    df_yt = collect_youtube()

    combined = pd.concat([df_gp, df_apple, df_yt], ignore_index=True)
    combined.to_csv(RAW_DIR / "telebirr_raw_combined.csv", index=False)
    print("\n=== RAW COLLECTION SUMMARY ===")
    print("Total raw rows:", len(combined))
    print(combined["source_platform"].value_counts())


if __name__ == "__main__":
    main()

