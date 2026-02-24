import time
import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image
from datetime import datetime
from typing import List

from ..camera import SharedCamera
from ..face_db import FaceDatabase
from ..recognizer import FaceRecognizer, RecognitionResult

CLR_BG      = "#0d1117"
CLR_PANEL   = "#161b22"
CLR_CARD    = "#1c2333"
CLR_ACCENT  = "#388bfd"
CLR_SUCCESS = "#3fb950"
CLR_WARN    = "#d29922"
CLR_DANGER  = "#f85149"
CLR_TEXT    = "#e6edf3"
CLR_MUTED   = "#8b949e"

PREVIEW_W, PREVIEW_H = 500, 360
MAX_HISTORY = 20


class ScanPanel:
    """
    פאנל ימני — זיהוי פנים בזמן אמת.
    """

    def __init__(self, parent, camera: SharedCamera, face_db: FaceDatabase):
        self.camera     = camera
        self.face_db    = face_db
        self.recognizer = FaceRecognizer(face_db)
        self._running   = False
        self._scanning  = False
        self._history:  List[str] = []

        self.frame = ctk.CTkFrame(parent, fg_color=CLR_PANEL, corner_radius=12)
        self._build()

    # ------------------------------------------------------------------ #
    # UI Build
    # ------------------------------------------------------------------ #

    def _build(self):
        f = self.frame

        # ── כותרת
        header = ctk.CTkFrame(f, fg_color=CLR_CARD, corner_radius=8)
        header.pack(fill="x", padx=14, pady=(14, 8))
        ctk.CTkLabel(header, text="🔍  זיהוי פנים",
                     font=ctk.CTkFont(size=17, weight="bold"),
                     text_color=CLR_TEXT).pack(side="left", padx=14, pady=10)
        self.scan_indicator = ctk.CTkLabel(
            header, text="● כבוי",
            font=ctk.CTkFont(size=12), text_color=CLR_MUTED)
        self.scan_indicator.pack(side="right", padx=14)

        # ── תצוגת מצלמה עם זיהוי
        cam_frame = ctk.CTkFrame(f, fg_color=CLR_CARD, corner_radius=8)
        cam_frame.pack(padx=14, pady=4)
        self.cam_label = ctk.CTkLabel(cam_frame, text="",
                                      width=PREVIEW_W, height=PREVIEW_H)
        self.cam_label.pack(padx=4, pady=4)

        # ── סטטוס נוכחי
        status_card = ctk.CTkFrame(f, fg_color=CLR_CARD, corner_radius=8)
        status_card.pack(padx=14, pady=4, fill="x")

        self.detected_label = ctk.CTkLabel(
            status_card,
            text="מזוהה: —",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=CLR_TEXT)
        self.detected_label.pack(side="left", padx=14, pady=10)

        self.conf_label = ctk.CTkLabel(
            status_card, text="",
            font=ctk.CTkFont(size=13), text_color=CLR_MUTED)
        self.conf_label.pack(side="right", padx=14)

        # ── כפתורי שליטה
        btn_frame = ctk.CTkFrame(f, fg_color="transparent")
        btn_frame.pack(padx=14, pady=4, fill="x")

        self.toggle_btn = ctk.CTkButton(
            btn_frame,
            text="▶  התחל זיהוי",
            command=self._toggle_scan,
            font=ctk.CTkFont(size=13, weight="bold"),
            height=38, corner_radius=8,
            fg_color=CLR_SUCCESS, hover_color="#2ea043")
        self.toggle_btn.pack(fill="x")

        # ── היסטוריה
        hist_header = ctk.CTkFrame(f, fg_color="transparent")
        hist_header.pack(padx=14, pady=(10, 2), fill="x")
        ctk.CTkLabel(hist_header, text="היסטוריית זיהויים",
                     font=ctk.CTkFont(size=13, weight="bold"),
                     text_color=CLR_TEXT).pack(side="left")
        ctk.CTkButton(
            hist_header, text="נקה", width=50, height=24,
            corner_radius=6, fg_color=CLR_CARD, hover_color="#21262d",
            font=ctk.CTkFont(size=11), text_color=CLR_MUTED,
            command=self._clear_history
        ).pack(side="right")

        self.hist_frame = ctk.CTkScrollableFrame(
            f, fg_color=CLR_CARD, corner_radius=8, height=175)
        self.hist_frame.pack(padx=14, pady=(2, 14), fill="x")
        self._refresh_history()

    # ------------------------------------------------------------------ #
    # Loop
    # ------------------------------------------------------------------ #

    def start(self):
        self._running = True
        self._update()

    def stop(self):
        self._running = False
        self.recognizer.stop()

    def _update(self):
        if not self._running:
            return
        frame = self.camera.get_frame()
        if frame is not None:
            if self._scanning:
                results = self.recognizer.get_results()
                display = self._draw_results(frame, results)
                self._update_status(results)
            else:
                display = frame
            self._show_frame(display)
        self.frame.after(33, self._update)

    def _show_frame(self, frame: np.ndarray):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        ctk_img = ctk.CTkImage(light_image=img, dark_image=img,
                               size=(PREVIEW_W, PREVIEW_H))
        self.cam_label.configure(image=ctk_img)
        self.cam_label.image = ctk_img

    # ------------------------------------------------------------------ #
    # Recognition overlay
    # ------------------------------------------------------------------ #

    def _draw_results(self, frame: np.ndarray,
                      results: List[RecognitionResult]) -> np.ndarray:
        out = frame.copy()
        for name, conf, (top, right, bottom, left) in results:
            known = name != "לא ידוע"
            color = (60, 220, 100) if known else (60, 80, 245)

            # מלבן
            cv2.rectangle(out, (left, top), (right, bottom), color, 2)

            # רקע לתווית
            label = f"{name}  {conf:.0%}" if known else "לא ידוע"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.7, 1)
            cv2.rectangle(out, (left, top - th - 14), (left + tw + 10, top), color, -1)
            cv2.putText(out, label, (left + 5, top - 6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.7, (10, 10, 10), 1)

        return out

    def _update_status(self, results: List[RecognitionResult]):
        if not results:
            self.detected_label.configure(text="מזוהה: —", text_color=CLR_MUTED)
            self.conf_label.configure(text="")
            return

        # הצג את הזיהוי הכי בטוח
        best = max(results, key=lambda r: r[1])
        name, conf, _ = best
        known = name != "לא ידוע"

        self.detected_label.configure(
            text=f"מזוהה: {name}",
            text_color=CLR_SUCCESS if known else CLR_DANGER)
        self.conf_label.configure(
            text=f"ביטחון: {conf:.0%}",
            text_color=CLR_TEXT)

        # הוסף להיסטוריה אם ידוע ועם ביטחון מספיק
        if known and conf >= 0.5:
            ts   = datetime.now().strftime("%H:%M:%S")
            entry = f"{ts}   {name}  ({conf:.0%})"
            # אל תכפול באותה שנייה
            if not self._history or not self._history[-1].startswith(ts[:7]):
                self._history.append(entry)
                if len(self._history) > MAX_HISTORY:
                    self._history.pop(0)
                self._refresh_history()

    # ------------------------------------------------------------------ #
    # Controls
    # ------------------------------------------------------------------ #

    def _toggle_scan(self):
        if self._scanning:
            self._scanning = False
            self.recognizer.stop()
            self.toggle_btn.configure(
                text="▶  התחל זיהוי",
                fg_color=CLR_SUCCESS, hover_color="#2ea043")
            self.scan_indicator.configure(text="● כבוי", text_color=CLR_MUTED)
            self.detected_label.configure(text="מזוהה: —", text_color=CLR_MUTED)
            self.conf_label.configure(text="")
        else:
            self._scanning = True
            self.recognizer = FaceRecognizer(self.face_db)
            self.recognizer.start(self.camera.get_frame)
            self.toggle_btn.configure(
                text="⏹  עצור",
                fg_color=CLR_DANGER, hover_color="#b91c1c")
            self.scan_indicator.configure(text="● פעיל", text_color=CLR_SUCCESS)

    def _clear_history(self):
        self._history.clear()
        self._refresh_history()

    def _refresh_history(self):
        for w in self.hist_frame.winfo_children():
            w.destroy()
        if not self._history:
            ctk.CTkLabel(self.hist_frame, text="אין זיהויים עדיין",
                         text_color=CLR_MUTED, font=ctk.CTkFont(size=12)
                         ).pack(pady=10)
            return
        for entry in reversed(self._history):
            ctk.CTkLabel(
                self.hist_frame, text=entry,
                font=ctk.CTkFont(size=12), text_color=CLR_TEXT,
                anchor="w"
            ).pack(fill="x", padx=10, pady=2)

    def refresh_db(self):
        """נקרא כשה-DB השתנה (נוסף פנים חדש)."""
        pass   # ה-recognizer ניגש ל-face_db ישירות
