import sys
import customtkinter as ctk

from ..camera import SharedCamera
from ..face_db import FaceDatabase
from ..recognizer import _analyzer_ready
from .add_panel import AddFacePanel
from .scan_panel import ScanPanel
from .image_panel import ImagePanel

CLR_HEADER  = "#0d1117"
CLR_BG      = "#0d1117"
CLR_TEXT    = "#e6edf3"
CLR_MUTED   = "#8b949e"
CLR_ACCENT  = "#388bfd"
CLR_SUCCESS = "#3fb950"


class App:
    def __init__(self):
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.root = ctk.CTk()
        self.root.title("🎭  Face Recognition Dashboard")
        self.root.geometry("1300x820")
        self.root.resizable(True, True)
        self.root.configure(fg_color=CLR_BG)

        self.camera  = SharedCamera(index=0)
        self.face_db = FaceDatabase()

        self._build_ui()

    # ------------------------------------------------------------------ #

    def _build_ui(self):
        # ── Header ──────────────────────────────────────────────────────
        header = ctk.CTkFrame(self.root, height=58, fg_color=CLR_HEADER,
                              corner_radius=0)
        header.pack(fill="x")
        header.pack_propagate(False)

        ctk.CTkLabel(
            header,
            text="🎭  Face Recognition Dashboard",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color=CLR_TEXT
        ).pack(side="left", padx=22, pady=14)

        self.db_count_label = ctk.CTkLabel(
            header, text=f"פנים במאגר: {self.face_db.count()}",
            font=ctk.CTkFont(size=13), text_color=CLR_MUTED)
        self.db_count_label.pack(side="right", padx=22)

        # ── מחוון טעינת מודל ────────────────────────────────────────────
        self.model_label = ctk.CTkLabel(
            header, text="⏳  טוען מודל AI…",
            font=ctk.CTkFont(size=12), text_color=CLR_MUTED)
        self.model_label.pack(side="right", padx=8)
        self._poll_model_ready()

        # ── Tab bar ─────────────────────────────────────────────────────
        tabview = ctk.CTkTabview(self.root, fg_color=CLR_BG,
                                 segmented_button_fg_color="#161b22",
                                 segmented_button_selected_color=CLR_ACCENT,
                                 segmented_button_selected_hover_color="#1f6feb",
                                 segmented_button_unselected_color="#161b22",
                                 segmented_button_unselected_hover_color="#21262d",
                                 text_color=CLR_TEXT,
                                 corner_radius=0)
        tabview.pack(fill="both", expand=True, padx=0, pady=0)

        tab_live  = tabview.add("📷  מצלמה חיה")
        tab_image = tabview.add("🖼️  זיהוי מתמונה")

        # ── Live tab: שני פאנלים זה לצד זה ─────────────────────────────
        tab_live.columnconfigure(0, weight=1)
        tab_live.columnconfigure(1, weight=1)
        tab_live.rowconfigure(0, weight=1)

        self.add_panel  = AddFacePanel(tab_live, self.camera, self.face_db,
                                       on_db_changed=self._on_db_changed)
        self.scan_panel = ScanPanel(tab_live, self.camera, self.face_db)

        self.add_panel.frame.grid(row=0, column=0, sticky="nsew",
                                  padx=(10, 5), pady=10)
        self.scan_panel.frame.grid(row=0, column=1, sticky="nsew",
                                   padx=(5, 10), pady=10)

        # ── Image tab ────────────────────────────────────────────────────
        self.image_panel = ImagePanel(tab_image, self.face_db)
        self.image_panel.frame.pack(fill="both", expand=True, padx=10, pady=10)

    # ------------------------------------------------------------------ #

    def _poll_model_ready(self):
        if _analyzer_ready.is_set():
            self.model_label.configure(text="✅  מודל מוכן", text_color=CLR_SUCCESS)
            self.root.after(3000, lambda: self.model_label.configure(text=""))
        else:
            self.root.after(500, self._poll_model_ready)

    def _on_db_changed(self):
        self.db_count_label.configure(
            text=f"פנים במאגר: {self.face_db.count()}")

    def run(self):
        if not self.camera.start():
            print("ERROR: לא ניתן לפתוח מצלמה")
            sys.exit(1)

        self.add_panel.start()
        self.scan_panel.start()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    def _on_close(self):
        self.add_panel.stop()
        self.scan_panel.stop()
        self.camera.stop()
        self.root.destroy()
