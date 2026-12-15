"""Main SplatForgePLY desktop application."""

from __future__ import annotations

import threading
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
from tkinterdnd2 import TkinterDnD

from splatforgeply import convert
from splatforgeply.ui import theme
from splatforgeply.ui.widgets.drop_zone import DropZone
from splatforgeply.ui.widgets.preview import PreviewCanvas
from splatforgeply.ui.widgets.settings import SettingsPanel

ctk.set_appearance_mode("Dark")


class App(ctk.CTk, TkinterDnD.DnDWrapper):
    """Desktop interface for converting Gaussian-splat PLY files."""

    def __init__(self) -> None:
        super().__init__()
        self.TkdndVersion = TkinterDnD._require(self)

        self.title("SplatForgePLY")
        self.geometry("1180x780")
        self.minsize(940, 640)
        self.configure(fg_color=theme.BG_COLOR)

        self.input_path: Path | None = None
        self.glb_bytes: bytes | None = None
        self.is_busy = False

        self.grid_columnconfigure(0, weight=1, uniform="main")
        self.grid_columnconfigure(1, weight=1, uniform="main")
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(
            row=0, column=0, columnspan=2,
            padx=24, pady=(18, 8), sticky="ew",
        )
        header.grid_columnconfigure(1, weight=1)

        brand = ctk.CTkFrame(header, fg_color="transparent")
        brand.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            brand, text="SplatForge",
            font=ctk.CTkFont(size=27, weight="bold"),
            text_color=theme.TEXT_MAIN,
        ).pack(side="left")
        ctk.CTkLabel(
            brand, text="PLY",
            font=ctk.CTkFont(size=27, weight="bold"),
            text_color=theme.ACCENT_PINK,
        ).pack(side="left", padx=(2, 0))

        self.status_lbl = ctk.CTkLabel(
            header, text="● Ready",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=theme.ACCENT_CYAN,
            anchor="e",
        )
        self.status_lbl.grid(row=0, column=1, sticky="e")

        left_frame = ctk.CTkFrame(self, fg_color="transparent")
        left_frame.grid(
            row=1, column=0, padx=(24, 12), pady=8, sticky="nsew",
        )
        left_frame.grid_rowconfigure(1, weight=1)
        left_frame.grid_columnconfigure(0, weight=1)

        self.drop_zone = DropZone(left_frame, self._on_file_selected)
        self.drop_zone.grid(row=0, column=0, sticky="ew")

        self.preview = PreviewCanvas(left_frame)
        self.preview.grid(row=1, column=0, pady=(12, 0), sticky="nsew")

        ctk.CTkButton(
            left_frame,
            text="Rotate Preview 90°",
            height=32,
            fg_color="transparent",
            border_width=1,
            border_color=theme.BORDER_COLOR,
            text_color=theme.TEXT_MUTED,
            command=self.preview.rotate_90,
        ).grid(row=2, column=0, pady=(8, 0))

        self.settings = SettingsPanel(self)
        self.settings.grid(
            row=1, column=1, padx=(12, 24), pady=8, sticky="nsew",
        )

        action_frame = ctk.CTkFrame(self, fg_color="transparent")
        action_frame.grid(
            row=2, column=0, columnspan=2,
            padx=24, pady=(8, 18), sticky="ew",
        )
        action_frame.grid_columnconfigure((0, 1), weight=1)

        self.btn_convert = ctk.CTkButton(
            action_frame,
            text="GENERATE PREVIEW",
            height=48,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color=theme.ACCENT_PURPLE,
            hover_color="#5a00cc",
            command=self._generate,
        )
        self.btn_convert.grid(row=0, column=0, padx=(0, 8), sticky="ew")

        self.btn_save = ctk.CTkButton(
            action_frame,
            text="SAVE GLB",
            height=48,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color=theme.ACCENT_PINK,
            hover_color="#cc0066",
            state="disabled",
            command=self._save,
        )
        self.btn_save.grid(row=0, column=1, padx=(8, 0), sticky="ew")

    def _on_file_selected(self, path: Path) -> None:
        """Select a new source and invalidate any previous conversion."""
        if self.is_busy:
            return
        self.input_path = path
        self.glb_bytes = None
        self.btn_save.configure(state="disabled")
        self.status_lbl.configure(
            text=f"● Selected: {path.name}",
            text_color=theme.ACCENT_CYAN,
        )
        self.preview.clear()

    def _set_busy(self, busy: bool) -> None:
        self.is_busy = busy
        state = "disabled" if busy else "normal"
        self.btn_convert.configure(
            state=state,
            text="PROCESSING..." if busy else (
                "REGENERATE PREVIEW" if self.glb_bytes else "GENERATE PREVIEW"
            ),
        )
        if busy:
            self.btn_save.configure(state="disabled")

    def _generate(self) -> None:
        """Run conversion away from the Tk event loop."""
        if self.is_busy:
            return
        if self.input_path is None:
            messagebox.showinfo(
                "Select a PLY file",
                "Choose a .ply file before generating a preview.",
            )
            return

        source_path = self.input_path
        options = self.settings.get_options()
        self.glb_bytes = None
        self._set_busy(True)
        self.status_lbl.configure(
            text="● Converting…",
            text_color=theme.ACCENT_PINK,
        )

        def worker() -> None:
            try:
                result = convert(source_path, output_path=None, **options)
                self.after(0, self._on_success, *result)
            except Exception as exc:
                self.after(0, self._on_error, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_success(self, glb_bytes, vertices, faces, colors) -> None:
        self._set_busy(False)
        self.glb_bytes = glb_bytes
        self.btn_convert.configure(text="REGENERATE PREVIEW")
        self.btn_save.configure(state="normal")
        self.preview.set_mesh(vertices, faces, colors)

        if self.settings.save_steps_var.get():
            steps_name = f"{self.input_path.stem}_steps"
            status = f"● Preview ready · Debug files: {steps_name}"
        else:
            status = "● Preview ready"
        self.status_lbl.configure(
            text=status,
            text_color=theme.ACCENT_CYAN,
        )

    def _on_error(self, message: str) -> None:
        self._set_busy(False)
        self.glb_bytes = None
        self.btn_save.configure(state="disabled")
        self.status_lbl.configure(
            text="● Conversion failed",
            text_color="#FF5A5F",
        )
        messagebox.showerror("Conversion failed", message)

    def _save(self) -> None:
        """Save the most recently generated GLB."""
        if not self.glb_bytes or self.input_path is None:
            return

        destination = filedialog.asksaveasfilename(
            title="Save GLB model",
            initialfile=self.input_path.with_suffix(".glb").name,
            filetypes=[("GLB models", "*.glb")],
            defaultextension=".glb",
        )
        if not destination:
            return

        try:
            Path(destination).write_bytes(self.glb_bytes)
        except OSError as exc:
            messagebox.showerror("Save failed", str(exc))
            return

        self.status_lbl.configure(
            text=f"● Saved: {Path(destination).name}",
            text_color=theme.ACCENT_CYAN,
        )


def main() -> None:
    """Launch the desktop application."""
    App().mainloop()


if __name__ == "__main__":
    main()
