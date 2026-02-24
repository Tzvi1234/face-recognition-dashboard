import threading
import cv2
import numpy as np
from typing import Optional


class SharedCamera:
    """
    מצלמה יחידה משותפת לשני הפאנלים.
    רץ ב-thread נפרד ומספק את הפריים האחרון לכל מי שמבקש.
    """

    def __init__(self, index: int = 0):
        self._index   = index
        self._cap:    Optional[cv2.VideoCapture] = None
        self._frame:  Optional[np.ndarray]       = None
        self._lock    = threading.Lock()
        self._running = False

    def start(self) -> bool:
        self._cap = cv2.VideoCapture(self._index)
        if not self._cap.isOpened():
            return False
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._cap.set(cv2.CAP_PROP_FPS, 30)
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()
        return True

    def _loop(self):
        while self._running:
            ret, frame = self._cap.read()
            if ret:
                frame = cv2.flip(frame, 1)   # מראה
                with self._lock:
                    self._frame = frame

    def get_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def stop(self):
        self._running = False
        if self._cap:
            self._cap.release()
