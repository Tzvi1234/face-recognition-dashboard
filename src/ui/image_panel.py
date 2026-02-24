import os
import threading
import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image
from tkinter import filedialog
from typing import Optional, List

from ..face_db import FaceDatabase
from ..recognizer import RecognitionResult

CLR_PANEL   = "#161b22"
CLR_CARD    = "#1c2333"
CLR_ACCENT  = "#388bfd"
CLR_SUCCESS = "#3fb950"
CLR_WARN    = "#d29922"
CLR_DANGER  = "#f85149"
CLR_TEXT    = "#e6edf3"
CLR_MUTED   = "#8b949e"

PREVIEW_W, PREVIEW_H = 640, 460

SUPPORTED = (
    ("תמונות", "*.jpg *.jpeg *.png *.bmp *.webp"),
    ("כל הקבצים", "*.*"),
)


class ImagePanel:
    """
    טאב עצמאי — העלאת תמונה וזיהוי פנים לפי המאגר.
    """

    def __init__(self, parent, face_db: FaceDatabase):
        self.face_db      = face_db
        self._orig_image: Optional[np.ndarray] = None   # BGR original
        self._result_image: Optional[np.ndarray] = None

        self.frame = ctk.CTkFrame(parent, fg_color=CLR_PANEL, corner_radius=12)
        self._build()

    # ------------------------------------------------------------------ #
    # UI Build
    # ------------------------------------------------------------------ #

    def _build(self):
        f = self.frame
        f.columnconfigure(0, weight=2)
        f.columnconfigure(1, weight=1)
        f.rowconfigure(1, weight=1)

        # ── כותרת + כפתורי פעולה ────────────────────────────────────────
        top_bar = ctk.CTkFrame(f, fg_color=CLR_CARD, corner_radius=8)
        top_bar.grid(row=0, column=0, columnspan=2,
                     sticky="ew", padx=14, pady=(14, 6))

        ctk.CTkLabel(
            top_bar, text="🖼️  זיהוי מתמונה",
            font=ctk.CTkFont(size=17, weight="bold"),
            text_color=CLR_TEXT
        ).pack(side="left", padx=14, pady=10)

        self.identify_btn = ctk.CTkButton(
            top_bar, text="🔍  זהה פנים",
            command=self._identify,
            font=ctk.CTkFont(size=13, weight="bold"),
            height=36, corner_radius=8,
            fg_color=CLR_ACCENT, hover_color="#1f6feb",
            state="disabled")
        self.identify_btn.pack(side="right", padx=6, pady=8)

        self.upload_btn = ctk.CTkButton(
            top_bar, text="📂  העלה תמונה",
            command=self._upload,
            font=ctk.CTkFont(size=13, weight="bold"),
            height=36, corner_radius=8,
            fg_color="#21262d", hover_color="#30363d")
        self.upload_btn.pack(side="right", padx=(6, 0), pady=8)

        # ── תצוגת תמונה (שמאל) ──────────────────────────────────────────
        img_card = ctk.CTkFrame(f, fg_color=CLR_CARD, corner_radius=8)
        img_card.grid(row=1, column=0, sticky="nsew", padx=(14, 6), pady=6)

        self.img_label = ctk.CTkLabel(
            img_card, text="אין תמונה — לחץ 'העלה תמונה'",
            font=ctk.CTkFont(size=14), text_color=CLR_MUTED,
            width=PREVIEW_W, height=PREVIEW_H)
        self.img_label.pack(expand=True, fill="both", padx=8, pady=8)

        # ── פאנל תוצאות (ימין) ──────────────────────────────────────────
        results_card = ctk.CTkFrame(f, fg_color=CLR_CARD, corner_radius=8)
        results_card.grid(row=1, column=1, sticky="nsew",
                          padx=(6, 14), pady=6)

        ctk.CTkLabel(
            results_card, text="תוצאות זיהוי",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=CLR_TEXT
        ).pack(padx=14, pady=(14, 4), anchor="w")

        self.status_label = ctk.CTkLabel(
            results_card, text="",
            font=ctk.CTkFont(size=12), text_color=CLR_MUTED)
        self.status_label.pack(padx=14, anchor="w")

        self.results_frame = ctk.CTkScrollableFrame(
            results_card, fg_color="#21262d", corner_radius=8)
        self.results_frame.pack(fill="both", expand=True, padx=10, pady=10)

        # ── שדה שם לשמירה ───────────────────────────────────────────────
        save_card = ctk.CTkFrame(results_card, fg_color="#21262d", corner_radius=8)
        save_card.pack(fill="x", padx=10, pady=(0, 10))

        ctk.CTkLabel(
            save_card, text="שמור פנים מתמונה זו למאגר:",
            font=ctk.CTkFont(size=12), text_color=CLR_MUTED
        ).pack(padx=10, pady=(8, 2), anchor="w")

        name_row = ctk.CTkFrame(save_card, fg_color="transparent")
        name_row.pack(fill="x", padx=10, pady=(2, 8))

        self.save_name_entry = ctk.CTkEntry(
            name_row, placeholder_text="שם...",
            font=ctk.CTkFont(size=12), height=32, corner_radius=6,
            fg_color=CLR_PANEL, border_color=CLR_ACCENT, text_color=CLR_TEXT)
        self.save_name_entry.pack(side="left", fill="x", expand=True)

        self.save_face_btn = ctk.CTkButton(
            name_row, text="💾 שמור",
            command=self._save_face_from_image,
            font=ctk.CTkFont(size=12, weight="bold"),
            width=70, height=32, corner_radius=6,
            fg_color=CLR_SUCCESS, hover_color="#2ea043",
            state="disabled")
        self.save_face_btn.pack(side="left", padx=(6, 0))

    # ------------------------------------------------------------------ #
    # Actions
    # ------------------------------------------------------------------ #

    def _upload(self):
        path = filedialog.askopenfilename(
            title="בחר תמונה",
            filetypes=SUPPORTED)
        if not path:
            return

        img = cv2.imread(path)
        if img is None:
            self.status_label.configure(
                text="❌  לא ניתן לפתוח תמונה זו", text_color=CLR_DANGER)
            return

        self._orig_image   = img
        self._result_image = None
        self._show_image(img)
        self.identify_btn.configure(state="normal")
        self.save_face_btn.configure(state="disabled")
        self.status_label.configure(
            text=f"תמונה נטענה:  {os.path.basename(path)}",
            text_color=CLR_MUTED)
        self._clear_results()

    def _identify(self):
        if self._orig_image is None:
            return
        self.identify_btn.configure(state="disabled", text="מזהה…")
        self.status_label.configure(text="מחפש פנים…", text_color=CLR_WARN)
        frame = self._orig_image.copy()
        threading.Thread(target=self._do_identify, args=(frame,), daemon=True).start()

    def _do_identify(self, frame: np.ndarray):
        import face_recognition

        rgb       = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(rgb, model="hog")
        encodings = face_recognition.face_encodings(rgb, locations)

        results: List[RecognitionResult] = []
        for enc, loc in zip(encodings, locations):
            name, conf = self.face_db.identify(enc)
            results.append((name, conf, loc))

        # annotate image
        annotated = self._annotate(frame, results)
        self.frame.after(0, lambda: self._on_identify_done(annotated, results))

    def _annotate(self, frame: np.ndarray,
                  results: List[RecognitionResult]) -> np.ndarray:
        out = frame.copy()
        for name, conf, (top, right, bottom, left) in results:
            known = name != "לא ידוע"
            color = (60, 220, 100) if known else (60, 80, 245)
            cv2.rectangle(out, (left, top), (right, bottom), color, 2)
            label = f"{name}  {conf:.0%}" if known else "לא ידוע"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.7, 1)
            cv2.rectangle(out, (left, top - th - 14), (left + tw + 10, top), color, -1)
            cv2.putText(out, label, (left + 5, top - 6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.7, (10, 10, 10), 1)
        return out

    def _on_identify_done(self, annotated: np.ndarray,
                          results: List[RecognitionResult]):
        self._result_image = annotated
        self.identify_btn.configure(state="normal", text="🔍  זהה פנים")
        self._show_image(annotated)
        self._render_results(results)

        if not results:
            self.status_label.configure(
                text="לא נמצאו פנים בתמונה", text_color=CLR_WARN)
        else:
            self.status_label.configure(
                text=f"נמצאו {len(results)} פנים", text_color=CLR_SUCCESS)
            # אפשר שמירה אם יש פנים שלא זוהו
            has_unknown = any(r[0] == "לא ידוע" for r in results)
            self.save_face_btn.configure(
                state="normal" if has_unknown else "disabled")

    def _save_face_from_image(self):
        name = self.save_name_entry.get().strip()
        if not self._orig_image is None and name:
            import face_recognition
            rgb  = cv2.cvtColor(self._orig_image, cv2.COLOR_BGR2RGB)
            locs = face_recognition.face_locations(rgb, model="hog")
            encs = face_recognition.face_encodings(rgb, locs)
            if encs:
                top, right, bottom, left = locs[0]
                crop = self._orig_image[top:bottom, left:right]
                self.face_db.add_face(name, encs[0], crop)
                self.save_name_entry.delete(0, "end")
                self.save_face_btn.configure(state="disabled")
                self.status_label.configure(
                    text=f"✅  '{name}' נשמר למאגר!", text_color=CLR_SUCCESS)

    # ------------------------------------------------------------------ #
    # Display helpers
    # ------------------------------------------------------------------ #

    def _show_image(self, frame: np.ndarray):
        # Scale to fit preview while keeping aspect ratio
        h, w = frame.shape[:2]
        scale = min(PREVIEW_W / w, PREVIEW_H / h)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        rgb     = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        img     = Image.fromarray(rgb)
        ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(nw, nh))
        self.img_label.configure(image=ctk_img, text="")
        self.img_label.image = ctk_img

    def _clear_results(self):
        for w in self.results_frame.winfo_children():
            w.destroy()

    def _render_results(self, results: List[RecognitionResult]):
        self._clear_results()
        if not results:
            ctk.CTkLabel(
                self.results_frame, text="לא נמצאו פנים",
                text_color=CLR_MUTED, font=ctk.CTkFont(size=13)
            ).pack(pady=20)
            return

        for i, (name, conf, _) in enumerate(results, 1):
            known = name != "לא ידוע"
            card  = ctk.CTkFrame(self.results_frame, fg_color=CLR_PANEL,
                                 corner_radius=8)
            card.pack(fill="x", pady=4, padx=4)

            ctk.CTkLabel(
                card, text=f"פנים #{i}",
                font=ctk.CTkFont(size=11), text_color=CLR_MUTED
            ).pack(anchor="w", padx=10, pady=(8, 0))

            ctk.CTkLabel(
                card,
                text=f"{'👤' if known else '❓'}  {name}",
                font=ctk.CTkFont(size=15, weight="bold"),
                text_color=CLR_SUCCESS if known else CLR_DANGER
            ).pack(anchor="w", padx=10)

            if known:
                # progress bar לביטחון
                bar_frame = ctk.CTkFrame(card, fg_color="transparent")
                bar_frame.pack(fill="x", padx=10, pady=(2, 8))
                ctk.CTkProgressBar(
                    bar_frame, width=160, height=8,
                    corner_radius=4,
                    progress_color=CLR_SUCCESS,
                    fg_color="#21262d"
                ).pack(side="left")
                ctk.CTkLabel(
                    bar_frame, text=f"  {conf:.0%}",
                    font=ctk.CTkFont(size=12), text_color=CLR_TEXT
                ).pack(side="left")
                # set bar value after pack
                card.winfo_children()[-2].winfo_children()[0].set(conf)
            else:
                ctk.CTkLabel(
                    card, text="לא זוהה במאגר",
                    font=ctk.CTkFont(size=12), text_color=CLR_WARN
                ).pack(anchor="w", padx=10, pady=(0, 8))
