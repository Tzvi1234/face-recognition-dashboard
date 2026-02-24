import os
import pickle
import numpy as np
from typing import Dict, List, Tuple
from numpy.linalg import norm

DB_PATH   = "faces_db.pkl"
FACES_DIR = "face_images"

# InsightFace normed_embedding — cosine similarity threshold
# ערכים: 1.0 = זהה, 0.0 = שונה לחלוטין
# ספף טוב: 0.35 (קצת יותר גמיש לתנאי תאורה שונים)
THRESHOLD = 0.35


class FaceDatabase:
    def __init__(self):
        self._db: Dict[str, List[np.ndarray]] = {}
        os.makedirs(FACES_DIR, exist_ok=True)
        self._load()

    # ------------------------------------------------------------------ #

    def add_face(self, name: str, embedding: np.ndarray,
                 face_image: np.ndarray | None = None):
        name = name.strip()
        if not name:
            return
        if name not in self._db:
            self._db[name] = []
        # שמור embedding מנורמל
        emb = embedding / (norm(embedding) + 1e-6)
        self._db[name].append(emb)

        if face_image is not None:
            import cv2
            path = os.path.join(FACES_DIR, f"{name}.jpg")
            cv2.imwrite(path, face_image)
        self._save()

    def remove_face(self, name: str):
        self._db.pop(name, None)
        path = os.path.join(FACES_DIR, f"{name}.jpg")
        if os.path.exists(path):
            os.remove(path)
        self._save()

    def get_names(self) -> List[str]:
        return list(self._db.keys())

    def get_face_image_path(self, name: str) -> str | None:
        path = os.path.join(FACES_DIR, f"{name}.jpg")
        return path if os.path.exists(path) else None

    def count(self) -> int:
        return len(self._db)

    # ------------------------------------------------------------------ #

    def identify(self, embedding: np.ndarray) -> Tuple[str, float]:
        """
        השוואת cosine similarity מול כל הפנים השמורות.
        מחזיר (שם, confidence 0-1).
        InsightFace מחזיר normed_embedding אז dot-product = cosine similarity.
        """
        if not self._db:
            return "לא ידוע", 0.0

        emb  = embedding / (norm(embedding) + 1e-6)
        best_name = "לא ידוע"
        best_sim  = -1.0

        for name, known_list in self._db.items():
            for known_emb in known_list:
                sim = float(np.dot(emb, known_emb))
                if sim > best_sim:
                    best_sim  = sim
                    best_name = name

        if best_sim < THRESHOLD:
            return "לא ידוע", 0.0

        # נרמל confidence לטווח [0, 1]
        confidence = (best_sim - THRESHOLD) / (1.0 - THRESHOLD)
        return best_name, min(confidence, 1.0)

    # ------------------------------------------------------------------ #

    def _save(self):
        with open(DB_PATH, "wb") as f:
            pickle.dump(self._db, f)

    def _load(self):
        if os.path.exists(DB_PATH):
            with open(DB_PATH, "rb") as f:
                self._db = pickle.load(f)
