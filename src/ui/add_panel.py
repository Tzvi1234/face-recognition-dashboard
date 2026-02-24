import threading
import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image
from typing import Optional

from ..camera import SharedCamera
from ..face_db import FaceDatabase
from ..recognizer import detect_and_encode

# ── צבעים ──────────────────────────────────────────────────────────────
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


class AddFacePanel:
    """
    פאנל שמאלי — הוספת פנים חדשות למאגר.
    """

    def __init__(self, parent, camera: SharedCamera, face_db: FaceDatabase,
                 on_db_changed=None):
        self.camera        = camera
        self.face_db       = face_db
        self.on_db_changed = on_db_changed   # callback כשהמאגר משתנה
        self._running      = False
        self._pending_enc: Optional[np.ndarray] = None
        self._pending_crop: Optional[np.ndarray] = None
        self._last_frame:  Optional[np.ndarray] = None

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
        ctk.CTkLabel(header, text="📸  הוספת פנים",
                     font=ctk.CTkFont(size=17, weight="bold"),
                     text_color=CLR_TEXT).pack(side="left", padx=14, pady=10)

        # ── תצוגת מצלמה
        cam_frame = ctk.CTkFrame(f, fg_color=CLR_CARD, corner_radius=8)
        cam_frame.pack(padx=14, pady=4)
        self.cam_label = ctk.CTkLabel(cam_frame, text="",
                                      width=PREVIEW_W, height=PREVIEW_H)
        self.cam_label.pack(padx=4, pady=4)

        # ── סטטוס זיהוי
        self.status_label = ctk.CTkLabel(
            f, text="ממתין לזיהוי פנים…",
            font=ctk.CTkFont(size=13), text_color=CLR_MUTED)
        self.status_label.pack(pady=(6, 2))

        # ── שדה שם
        name_frame = ctk.CTkFrame(f, fg_color="transparent")
        name_frame.pack(padx=14, pady=4, fill="x")
        ctk.CTkLabel(name_frame, text="שם:", font=ctk.CTkFont(size=13),
                     text_color=CLR_TEXT, width=40).pack(side="left")
        self.name_entry = ctk.CTkEntry(
            name_frame,
            placeholder_text="הקלד שם...",
            font=ctk.CTkFont(size=13),
            height=36, corner_radius=8,
            fg_color=CLR_CARD, border_color=CLR_ACCENT,
            text_color=CLR_TEXT)
        self.name_entry.pack(side="left", fill="x", expand=True, padx=(8, 0))

        # ── כפתורים
        btn_frame = ctk.CTkFrame(f, fg_color="transparent")
        btn_frame.pack(padx=14, pady=6, fill="x")

        self.capture_btn = ctk.CTkButton(
            btn_frame, text="📷  צלם פנים",
            command=self._capture,
            font=ctk.CTkFont(size=13, weight="bold"),
            height=38, corner_radius=8,
            fg_color=CLR_ACCENT, hover_color="#1f6feb")
        self.capture_btn.pack(side="left", expand=True, fill="x", padx=(0, 4))

        self.save_btn = ctk.CTkButton(
            btn_frame, text="💾  שמור",
            command=self._save,
            font=ctk.CTkFont(size=13, weight="bold"),
            height=38, corner_radius=8,
            fg_color=CLR_SUCCESS, hover_color="#2ea043",
            state="disabled")
        self.save_btn.pack(side="left", expand=True, fill="x", padx=(4, 0))

        # ── רשימת פנים שמורות
        list_header = ctk.CTkFrame(f, fg_color="transparent")
        list_header.pack(padx=14, pady=(10, 2), fill="x")
        ctk.CTkLabel(list_header, text="פנים שמורות במאגר",
                     font=ctk.CTkFont(size=13, weight="bold"),
                     text_color=CLR_TEXT).pack(side="left")
        self.count_label = ctk.CTkLabel(list_header, text="(0)",
                                        font=ctk.CTkFont(size=12),
                                        text_color=CLR_MUTED)
        self.count_label.pack(side="left", padx=6)

        self.list_frame = ctk.CTkScrollableFrame(
            f, fg_color=CLR_CARD, corner_radius=8, height=160)
        self.list_frame.pack(padx=14, pady=(2, 14), fill="x")
        self._refresh_list()

    # ------------------------------------------------------------------ #
    # Loop
    # ------------------------------------------------------------------ #

    def start(self):
        self._running = True
        self._update()

    def stop(self):
        self._running = False

    def _update(self):
        if not self._running:
            return
        frame = self.camera.get_frame()
        if frame is not None:
            self._last_frame = frame
            self._show_frame(frame)
        self.frame.after(33, self._update)

    def _show_frame(self, frame: np.ndarray):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        ctk_img = ctk.CTkImage(light_image=img, dark_image=img,
                               size=(PREVIEW_W, PREVIEW_H))
        self.cam_label.configure(image=ctk_img)
        self.cam_label.image = ctk_img   # keep reference

    # ------------------------------------------------------------------ #
    # Actions
    # ------------------------------------------------------------------ #

    def _capture(self):
        if self._last_frame is None:
            return
        self.capture_btn.configure(state="disabled", text="מזהה…")
        frame = self._last_frame.copy()
        threading.Thread(target=self._do_detect, args=(frame,), daemon=True).start()

    def _do_detect(self, frame: np.ndarray):
        enc, crop = detect_and_encode(frame)
        # חזרה ל-UI thread
        self.frame.after(0, lambda: self._on_detect_done(enc, crop))

    def _on_detect_done(self, enc, crop):
        self.capture_btn.configure(state="normal", text="📷  צלם פנים")
        if enc is None:
            self.status_label.configure(
                text="❌  לא זוהו פנים — נסה שוב", text_color=CLR_DANGER)
            self.save_btn.configure(state="disabled")
        else:
            self._pending_enc  = enc
            self._pending_crop = crop
            self.status_label.configure(
                text="✅  פנים נמצאו — הקלד שם ולחץ שמור", text_color=CLR_SUCCESS)
            self.save_btn.configure(state="normal")

    def _save(self):
        name = self.name_entry.get().strip()
        if not name:
            self.status_label.configure(
                text="⚠️  נא להקליד שם", text_color=CLR_WARN)
            return
        if self._pending_enc is None:
            return

        self.face_db.add_face(name, self._pending_enc, self._pending_crop)
        self._pending_enc  = None
        self._pending_crop = None
        self.name_entry.delete(0, "end")
        self.save_btn.configure(state="disabled")
        self.status_label.configure(
            text=f"✅  '{name}' נשמר בהצלחה!", text_color=CLR_SUCCESS)
        self._refresh_list()
        if self.on_db_changed:
            self.on_db_changed()

    def _delete_face(self, name: str):
        self.face_db.remove_face(name)
        self._refresh_list()
        if self.on_db_changed:
            self.on_db_changed()

    def _refresh_list(self):
        # נקה
        for w in self.list_frame.winfo_children():
            w.destroy()
        names = self.face_db.get_names()
        self.count_label.configure(text=f"({len(names)})")
        if not names:
            ctk.CTkLabel(self.list_frame, text="אין פנים שמורות עדיין",
                         text_color=CLR_MUTED, font=ctk.CTkFont(size=12)
                         ).pack(pady=10)
            return
        for name in names:
            row = ctk.CTkFrame(self.list_frame, fg_color="#21262d", corner_radius=6)
            row.pack(fill="x", pady=3, padx=4)
            ctk.CTkLabel(row, text=f"👤  {name}",
                         font=ctk.CTkFont(size=13), text_color=CLR_TEXT
                         ).pack(side="left", padx=10, pady=6)
            ctk.CTkButton(
                row, text="✕", width=28, height=24, corner_radius=6,
                fg_color=CLR_DANGER, hover_color="#b91c1c",
                font=ctk.CTkFont(size=11),
                command=lambda n=name: self._delete_face(n)
            ).pack(side="right", padx=6, pady=4)
