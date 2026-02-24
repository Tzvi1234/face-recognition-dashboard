"""
מנהל יומן "מי עבר?" — שומר רשימה של כל האנשים שזוהו, עם deduplication.
"""

import time
from datetime import datetime
from threading import Lock
from typing import Dict, List


class LogManager:
    DEBOUNCE_SEC = 5     # זמן מינימלי בין שתי הופעות של אותו אדם

    def __init__(self):
        self._log:       List[Dict] = []
        self._lock       = Lock()
        self._last_seen: Dict[str, float] = {}
        self._unique:    set = set()

    def add_entry(self, name: str, confidence: float):
        """הוסף זיהוי. מתעלם אם אותו אדם נראה לפני פחות מ-DEBOUNCE_SEC."""
        now  = time.time()
        last = self._last_seen.get(name, 0.0)
        if now - last < self.DEBOUNCE_SEC:
            return
        self._last_seen[name] = now
        self._unique.add(name)

        with self._lock:
            self._log.append({
                "name":       name,
                "confidence": round(float(confidence), 2),
                "time":       datetime.now().strftime("%H:%M:%S"),
                "ts":         now,
            })

    def get_log(self, last: int = 0) -> List[Dict]:
        with self._lock:
            entries = list(self._log)
        return entries[-last:] if last else entries

    def clear(self):
        with self._lock:
            self._log.clear()
        self._last_seen.clear()
        self._unique.clear()

    def total_unique(self) -> int:
        return len(self._unique)
