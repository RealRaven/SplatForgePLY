"""Drag and drop zone widget."""
import tkinter as tk
from pathlib import Path
import customtkinter as ctk
from splatforgeply.ui import theme

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    HAS_DND = True
except ImportError:
    HAS_DND = False

class DropZone(ctk.CTkFrame):
    def __init__(self, master, on_file_selected):
        super().__init__(master, fg_color=theme.CARD_BG, corner_radius=16, border_width=1, border_color=theme.BORDER_COLOR)
        self.on_file_selected = on_file_selected

        self.label = ctk.CTkLabel(self, text="1. Input Source", font=ctk.CTkFont(size=14, weight="bold"), text_color=theme.TEXT_MUTED)
        self.label.pack(anchor="w", padx=20, pady=(20, 10))

        self.zone = ctk.CTkFrame(self, height=120, corner_radius=12, fg_color="#1E1833", border_width=2, border_color=theme.ACCENT_PURPLE)
        self.zone.pack(fill="x", padx=20, pady=10)
        self.zone.pack_propagate(False)

        drop_text = "Drop .ply here\nor click to browse" if HAS_DND else "Click to browse"
        self.drop_label = ctk.CTkLabel(self.zone, text=drop_text, font=ctk.CTkFont(size=15), text_color=theme.TEXT_MUTED)
        self.drop_label.place(relx=0.5, rely=0.5, anchor="center")

        self.drop_label.bind("<Button-1>", lambda e: self._browse())
        self.zone.bind("<Button-1>", lambda e: self._browse())

        if HAS_DND:
            self.zone.drop_target_register(DND_FILES)
            self.zone.dnd_bind("<<Drop>>", self._on_drop)
            self.drop_label.drop_target_register(DND_FILES)
            self.drop_label.dnd_bind("<<Drop>>", self._on_drop)

    def _browse(self):
        from tkinter import filedialog
        p = filedialog.askopenfilename(filetypes=[("PLY Files", "*.ply")])
        if p:
            self._set_file(Path(p))

    def _on_drop(self, event):
        raw = event.data
        if raw.startswith("{") and raw.endswith("}"):
            raw = raw[1:-1]
        self._set_file(Path(raw))

    def _set_file(self, path: Path):
        if path.suffix.lower() != ".ply":
            from tkinter import messagebox
            messagebox.showwarning("Invalid File", "Please select a .ply file.")
            return
        self.drop_label.configure(text=f"✓ {path.name}", text_color=theme.ACCENT_CYAN)
        self.on_file_selected(path)