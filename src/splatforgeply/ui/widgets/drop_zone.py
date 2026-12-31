"""Styled PLY/ZIP source picker with optional native drag-and-drop."""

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
    DND_FILES = None
    HAS_DND = False


class DropZone(ctk.CTkFrame):
    """Clickable source card that accepts one PLY file or a ZIP of PLY files."""

    def __init__(self, master, on_file_selected):
        super().__init__(
            master,
            fg_color=theme.CARD_BG,
            corner_radius=15,
            border_width=1,
            border_color=theme.BORDER_COLOR,
        )
        self.on_file_selected = on_file_selected
        self.selected_path: Path | None = None
        self.grid_columnconfigure(0, weight=1)

        top = ctk.CTkFrame(self, fg_color="transparent")
        top.grid(row=0, column=0, padx=17, pady=(13, 7), sticky="ew")
        top.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            top,
            text="01  /  SOURCE FILE",
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=12, weight="bold"),
            text_color=theme.TEXT_MAIN,
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            top,
            text="PLY / ZIP INPUT",
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=9, weight="bold"),
            text_color=theme.ACCENT_RED,
        ).grid(row=0, column=1, sticky="e")

        self.zone = ctk.CTkFrame(
            self,
            height=76,
            corner_radius=11,
            fg_color=theme.SURFACE_INSET,
            border_width=1,
            border_color=theme.BORDER_SOFT,
        )
        self.zone.grid(row=1, column=0, padx=15, pady=(0, 14), sticky="ew")
        self.zone.grid_propagate(False)
        self.zone.grid_columnconfigure(0, weight=1)

        self.drop_label = ctk.CTkLabel(
            self.zone,
            text=(
                "DROP A .PLY OR .ZIP HERE  ·  OR BROWSE"
                if HAS_DND
                else "SELECT A .PLY FILE OR ZIP ARCHIVE"
            ),
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=11, weight="bold"),
            text_color=theme.TEXT_MUTED,
            anchor="w",
        )
        self.drop_label.grid(row=0, column=0, padx=14, pady=(12, 2), sticky="ew")

        self.detail_label = ctk.CTkLabel(
            self.zone,
            text="Single PLY preview or ZIP batch conversion · binary or ASCII PLY",
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=9),
            text_color=theme.TEXT_DIM,
            anchor="w",
        )
        self.detail_label.grid(row=1, column=0, padx=14, pady=(0, 10), sticky="ew")

        self.browse_button = ctk.CTkButton(
            self.zone,
            text="BROWSE",
            width=96,
            height=32,
            corner_radius=8,
            fg_color=theme.ACCENT_RED,
            hover_color=theme.ACCENT_RED_HOVER,
            text_color=theme.TEXT_INVERSE,
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=10, weight="bold"),
            command=self._browse,
        )
        self.browse_button.grid(row=0, column=1, rowspan=2, padx=12, pady=10)

        self.zone.bind("<Enter>", self._on_enter)
        self.zone.bind("<Leave>", self._on_leave)
        self.drop_label.bind("<Button-1>", self._browse)
        self.detail_label.bind("<Button-1>", self._browse)
        if HAS_DND:
            for widget in (self.zone, self.drop_label, self.detail_label):
                widget.drop_target_register(DND_FILES)
                widget.dnd_bind("<<Drop>>", self._on_drop)

    def _on_enter(self, _event=None) -> None:
        self.zone.configure(border_color=theme.ACCENT_RED)

    def _on_leave(self, _event=None) -> None:
        border = theme.ACCENT_RED if self.selected_path else theme.BORDER_SOFT
        self.zone.configure(border_color=border)

    def _browse(self, _event=None) -> None:
        path = filedialog.askopenfilename(
            title="Select a PLY file or ZIP archive",
            filetypes=[("PLY files and ZIP archives", "*.ply *.zip"),
                       ("PLY files", "*.ply"), ("ZIP archives", "*.zip")],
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
        if len(dropped_paths) > 1:
            messagebox.showinfo(
                "One source at a time",
                "Drop one PLY file or one ZIP archive. Use BATCH → ZIP to select multiple PLY files.",
            )
            return "break"

        self._set_file(Path(dropped_paths[0]))
        return "break"

    def _set_file(self, path: Path) -> None:
        path = path.expanduser()
        if path.suffix.lower() not in {".ply", ".zip"}:
            messagebox.showwarning(
                "Unsupported file",
                "Please select a .ply file or a .zip archive containing PLY files.",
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
            text=path.name,
            text_color=theme.TEXT_MAIN,
        )
        size_text = f"{path.stat().st_size / (1024 * 1024):.1f} MB"
        self.detail_label.configure(
            text=(f"ZIP INPUT  ·  {size_text}  ·  use BATCH → ZIP to convert all PLYs"
                  if path.suffix.lower() == ".zip"
                  else f"PLY INPUT  ·  {size_text}  ·  click Browse to replace"),
            text_color=theme.ACCENT_RED,
        )
        self.zone.configure(border_color=theme.ACCENT_RED)
        self.on_file_selected(path)
