"""
מנוע זיהוי פנים מבוסס InsightFace + ONNX Runtime.
אין צורך בקומפילציה — עובד על כל גרסת Python ו-Windows.

המודלים מורידים אוטומטית בהרצה הראשונה (~330MB) אל ~/.insightface/models/
"""

import threading
import time
import numpy as np
import cv2
from typing import List, Tuple, Optional, Callable
from numpy.linalg import norm

from .face_db import FaceDatabase

RecognitionResult = Tuple[str, float, Tuple[int, int, int, int]]  # name, conf, (top,right,bottom,left)

# ── Singleton analyzer (נטען פעם אחת) ──────────────────────────────────
_analyzer      = None
_analyzer_lock = threading.Lock()
_analyzer_ready = threading.Event()


def _build_analyzer():
    global _analyzer
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(
        name="buffalo_l",
        providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(480, 480))
    _analyzer = app
    _analyzer_ready.set()


def preload():
    """מאתחל את המודל ב-background thread (קרא אחת בהפעלת האפליקציה)."""
    threading.Thread(target=_build_analyzer, daemon=True).start()


def get_analyzer():
    if _analyzer is None:
        _analyzer_ready.wait()  # חכה עד שייטען
    return _analyzer


# ── ממשק ציבורי ─────────────────────────────────────────────────────────

def detect_and_encode(frame: np.ndarray
                      ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    מאתר פנים יחידות ומחזיר (embedding 512-d, face_crop BGR).
    מחזיר (None, None) אם לא נמצאו פנים.
    """
    analyzer = get_analyzer()
    if analyzer is None:
        return None, None
    faces = analyzer.get(frame)
    if not faces:
        return None, None
    face = max(faces, key=lambda f: f.det_score)
    x1, y1, x2, y2 = [max(0, int(v)) for v in face.bbox]
    crop = frame[y1:y2, x1:x2]
    return face.normed_embedding, crop


def detect_all(frame: np.ndarray
               ) -> List[Tuple[np.ndarray, Tuple[int, int, int, int], float]]:
    """
    מאתר את כל הפנים בתמונה.
    מחזיר רשימה של (embedding, (top, right, bottom, left), det_score).
    """
    analyzer = get_analyzer()
    if analyzer is None:
        return []
    results = []
    for face in analyzer.get(frame):
        x1, y1, x2, y2 = [max(0, int(v)) for v in face.bbox]
        results.append((face.normed_embedding, (y1, x2, y2, x1), float(face.det_score)))
    return results


# ── Thread זיהוי רציף ───────────────────────────────────────────────────

class FaceRecognizer:
    def __init__(self, face_db: FaceDatabase):
        self.face_db    = face_db
        self._results:  List[RecognitionResult] = []
        self._lock      = threading.Lock()
        self._running   = False
        self._get_frame: Optional[Callable] = None

    def start(self, get_frame_callback: Callable):
        self._get_frame = get_frame_callback
        self._running   = True
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self._running = False

    def get_results(self) -> List[RecognitionResult]:
        with self._lock:
            return list(self._results)

    def _loop(self):
        # ממתין שהמודל ייטען
        _analyzer_ready.wait()
        analyzer = get_analyzer()
        while self._running:
            frame = self._get_frame()
            if frame is not None:
                results = self._process(frame, analyzer)
                with self._lock:
                    self._results = results
            time.sleep(0.12)

    def _process(self, frame: np.ndarray, analyzer) -> List[RecognitionResult]:
        results = []
        for face in analyzer.get(frame):
            name, conf = self.face_db.identify(face.normed_embedding)
            x1, y1, x2, y2 = [max(0, int(v)) for v in face.bbox]
            results.append((name, conf, (y1, x2, y2, x1)))
        return results
