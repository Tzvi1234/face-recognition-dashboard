import os
import pickle
import numpy as np
from typing import Dict, List, Tuple

DB_PATH   = "faces_db.pkl"
FACES_DIR = "face_images"


class FaceDatabase:
    """
    מאגר פנים — שומר encodings (וקטור 128 מימד לכל פנים).
    כל אדם יכול להיות עם מספר encodings (מזוויות שונות) לדיוק גבוה יותר.
    """

    def __init__(self):
        self._db: Dict[str, List[np.ndarray]] = {}   # name → [encoding, ...]
        os.makedirs(FACES_DIR, exist_ok=True)
        self._load()

    # ------------------------------------------------------------------ #

    def add_face(self, name: str, encoding: np.ndarray,
                 face_image: np.ndarray | None = None):
        """הוסף encoding לאדם. שמור תמונת פנים אם סופקה."""
        name = name.strip()
        if not name:
            return
        if name not in self._db:
            self._db[name] = []
        self._db[name].append(encoding)

        # שמור תמונה (לתצוגה בפאנל)
        if face_image is not None:
            import cv2
            img_path = os.path.join(FACES_DIR, f"{name}.jpg")
            cv2.imwrite(img_path, face_image)

        self._save()

    def remove_face(self, name: str):
        self._db.pop(name, None)
        # מחק תמונה אם קיימת
        img_path = os.path.join(FACES_DIR, f"{name}.jpg")
        if os.path.exists(img_path):
            os.remove(img_path)
        self._save()

    def get_names(self) -> List[str]:
        return list(self._db.keys())

    def get_face_image_path(self, name: str) -> str | None:
        path = os.path.join(FACES_DIR, f"{name}.jpg")
        return path if os.path.exists(path) else None

    def count(self) -> int:
        return len(self._db)

    # ------------------------------------------------------------------ #

    def identify(self, encoding: np.ndarray,
                 tolerance: float = 0.55) -> Tuple[str, float]:
        """
        מחזיר (שם, confidence 0-1).
        confidence=1 → התאמה מושלמת, confidence=0 → לא זוהה.
        """
        import face_recognition

        if not self._db:
            return "לא ידוע", 0.0

        best_name       = "לא ידוע"
        best_confidence = 0.0

        for name, known_encodings in self._db.items():
            distances   = face_recognition.face_distance(known_encodings, encoding)
            min_dist    = float(min(distances))
            confidence  = max(0.0, 1.0 - min_dist / tolerance)
            if min_dist <= tolerance and confidence > best_confidence:
                best_name       = name
                best_confidence = confidence

        return best_name, min(best_confidence, 1.0)

    # ------------------------------------------------------------------ #

    def _save(self):
        with open(DB_PATH, "wb") as f:
            pickle.dump(self._db, f)

    def _load(self):
        if os.path.exists(DB_PATH):
            with open(DB_PATH, "rb") as f:
                self._db = pickle.load(f)
