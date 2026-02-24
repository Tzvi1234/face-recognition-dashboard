"""
אימון אוטומטי — מוריד תמונות מ-DuckDuckGo, מחלץ פנים ושומר למסד.
"""

import asyncio
from typing import AsyncIterator, Dict, Any

import cv2
import numpy as np
import requests

from .recognizer import detect_and_encode
from .face_db import FaceDatabase

# נעילה למניעת שתי הורדות מקבילות שיחסמו את InsightFace
_train_lock = asyncio.Lock()

N_IMAGES  = 40
TIMEOUT   = 8          # שניות לבקשת HTTP
MIN_BYTES = 2_000      # תמונה פחות מ-2KB — כנראה שגיאה

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


async def auto_train_stream(
    name:     str,
    query:    str,
    face_db:  FaceDatabase,
    n_images: int = N_IMAGES,
) -> AsyncIterator[Dict[str, Any]]:
    """
    Generator שמייצר אירועי SSE בזמן אמת.
    כל אירוע הוא dict עם: status, progress, message, ועוד.
    """
    async with _train_lock:
        yield _ev("searching", 2, f"🔍 מחפש תמונות של '{name}'...")

        # ── שלב 1: חיפוש ──────────────────────────────────────────────
        try:
            urls = await asyncio.to_thread(_search_images, query, n_images)
        except Exception as exc:
            yield _ev("error", 0, f"❌ שגיאת חיפוש: {exc}")
            return

        if not urls:
            yield _ev("error", 0, "❌ לא נמצאו תמונות — נסה שאילתה אחרת")
            return

        yield _ev("found", 5, f"✅ נמצאו {len(urls)} תמונות, מוריד ומעבד...",
                  total=len(urls))

        # ── שלב 2: הורדה + חילוץ פנים ────────────────────────────────
        added   = 0
        skipped = 0

        for i, url in enumerate(urls):
            emb, crop = await asyncio.to_thread(_download_and_encode, url)
            if emb is not None:
                face_db.add_face(name, emb, crop)
                added += 1
            else:
                skipped += 1

            progress = 5 + int((i + 1) / len(urls) * 90)
            yield _ev(
                "processing", progress,
                f"עיבד {i+1}/{len(urls)}  •  פנים שנשמרו: {added}",
                current=i + 1,
                total=len(urls),
                added=added,
                skipped=skipped,
            )
            await asyncio.sleep(0.01)   # אל תחסום את event loop

        # ── שלב 3: סיכום ──────────────────────────────────────────────
        if added == 0:
            yield _ev("error", 100,
                      f"⚠️ לא נמצאו פנים ב-{len(urls)} תמונות. "
                      "נסה שאילתה ספציפית יותר (שם + 'face portrait').")
        else:
            yield _ev("done", 100,
                      f"🎉 '{name}' מוכן!  {added} תמונות נשמרו.",
                      added=added)


# ── helpers ───────────────────────────────────────────────────────────────────

def _search_images(query: str, n: int) -> list[str]:
    """מחזיר רשימת URLs של תמונות מ-DuckDuckGo."""
    from duckduckgo_search import DDGS
    results = list(DDGS().images(query, max_results=n))
    return [r["image"] for r in results if r.get("image")]


def _download_and_encode(url: str):
    """
    מוריד תמונה מ-URL, מחלץ פנים ומחזיר (embedding, crop).
    מחזיר (None, None) אם נכשל.
    """
    try:
        resp = requests.get(url, timeout=TIMEOUT, headers=_HEADERS)
        if resp.status_code != 200 or len(resp.content) < MIN_BYTES:
            return None, None
        arr = np.frombuffer(resp.content, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None, None
        return detect_and_encode(img)
    except Exception:
        return None, None


def _ev(status: str, progress: int, message: str, **extra) -> Dict[str, Any]:
    return {"status": status, "progress": progress, "message": message, **extra}
