import threading
import time
import cv2
import numpy as np
from typing import List, Tuple, Optional, Callable

from .face_db import FaceDatabase

# (שם, confidence, (top, right, bottom, left))
RecognitionResult = Tuple[str, float, Tuple[int, int, int, int]]


def detect_and_encode(frame: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    מאתר פנים יחידות בפריים ומחזיר (encoding, face_crop).
    מחזיר (None, None) אם לא נמצאו פנים.
    """
    import face_recognition
    rgb       = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    locations = face_recognition.face_locations(rgb, model="hog")
    if not locations:
        return None, None
    encodings = face_recognition.face_encodings(rgb, locations[:1])
    if not encodings:
        return None, None

    top, right, bottom, left = locations[0]
    face_crop = frame[top:bottom, left:right]
    return encodings[0], face_crop


class FaceRecognizer:
    """
    רץ ב-thread נפרד, מקבל פריימים מהמצלמה,
    מזהה פנים ומחזיר תוצאות ל-UI.
    """

    def __init__(self, face_db: FaceDatabase):
        self.face_db       = face_db
        self._results:     List[RecognitionResult] = []
        self._lock         = threading.Lock()
        self._running      = False
        self._get_frame:   Optional[Callable] = None

    def start(self, get_frame_callback: Callable):
        self._get_frame = get_frame_callback
        self._running   = True
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self._running = False

    def get_results(self) -> List[RecognitionResult]:
        with self._lock:
            return list(self._results)

    # ------------------------------------------------------------------ #

    def _loop(self):
        import face_recognition
        while self._running:
            frame = self._get_frame()
            if frame is not None:
                results = self._process(frame, face_recognition)
                with self._lock:
                    self._results = results
            time.sleep(0.12)   # ~8 recognitions/sec

    def _process(self, frame: np.ndarray, fr) -> List[RecognitionResult]:
        # מוריד רזולוציה לזירוז
        small  = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        rgb    = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        locs   = fr.face_locations(rgb, model="hog")
        encs   = fr.face_encodings(rgb, locs)

        results = []
        for enc, loc in zip(encs, locs):
            name, conf = self.face_db.identify(enc)
            top, right, bottom, left = [x * 2 for x in loc]   # scale back
            results.append((name, conf, (top, right, bottom, left)))
        return results
