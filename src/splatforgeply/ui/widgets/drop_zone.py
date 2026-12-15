"""PLY input selection and optional drag-and-drop widget."""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk

from splatforgeply.ui import theme

try:
    from tkinterdnd2 import DND_FILES
    HAS_DND = True
except ImportError:
    HAS_DND = False


class DropZone(ctk.CTkFrame):
    """Clickable PLY picker with optional native file dropping."""

    def __init__(self, master, on_file_selected):
        super().__init__(
            master,
            fg_color=theme.CARD_BG,
            corner_radius=16,
            border_width=1,
            border_color=theme.BORDER_COLOR,
        )
        self.on_file_selected = on_file_selected
        self.selected_path: Path | None = None

        self.label = ctk.CTkLabel(
            self,
            text="1. Input Source",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=theme.TEXT_MUTED,
        )
        self.label.pack(anchor="w", padx=20, pady=(18, 8))

        self.zone = ctk.CTkFrame(
            self,
            height=112,
            corner_radius=12,
            fg_color="#1E1833",
            border_width=2,
            border_color=theme.ACCENT_PURPLE,
        )
        self.zone.pack(fill="x", padx=20, pady=(4, 18))
        self.zone.pack_propagate(False)

        prompt = "Drop a .ply file here\nor click to browse" if HAS_DND else (
            "Click to browse for a .ply file"
        )
        self.drop_label = ctk.CTkLabel(
            self.zone,
            text=prompt,
            font=ctk.CTkFont(size=14),
            text_color=theme.TEXT_MUTED,
            justify="center",
        )
        self.drop_label.place(relx=0.5, rely=0.5, anchor="center")

        for widget in (self.zone, self.drop_label):
            widget.bind("<Button-1>", self._browse)
            if HAS_DND:
                widget.drop_target_register(DND_FILES)
                widget.dnd_bind("<<Drop>>", self._on_drop)

    def _browse(self, _event=None) -> None:
        path = filedialog.askopenfilename(
            title="Select a Gaussian-splat PLY file",
            filetypes=[("PLY files", "*.ply"), ("All files", "*.*")],
        )
        if path:
            self._set_file(Path(path))

    def _on_drop(self, event):
        """Parse Tcl's file list safely, including paths containing spaces."""
        try:
            dropped_paths = self.tk.splitlist(event.data)
        except (ValueError, tk.TclError):
            dropped_paths = (event.data,)

        if not dropped_paths:
            return "break"

        path = Path(dropped_paths[0])
        if len(dropped_paths) > 1:
            messagebox.showinfo(
                "One file at a time",
                "Please drop one PLY file at a time.",
            )
            return "break"

        self._set_file(path)
        return "break"

    def _set_file(self, path: Path) -> None:
        path = path.expanduser()
        if path.suffix.lower() != ".ply":
            messagebox.showwarning(
                "Unsupported file",
                "Please select a file with the .ply extension.",
            )
            return
        if not path.is_file():
            messagebox.showwarning(
                "File not found",
                f"The selected file does not exist:\n{path}",
            )
            return

        self.selected_path = path
        self.drop_label.configure(
            text=f"✓ {path.name}\nClick to choose another file",
            text_color=theme.ACCENT_CYAN,
        )
        self.zone.configure(border_color=theme.ACCENT_CYAN)
        self.on_file_selected(path)
