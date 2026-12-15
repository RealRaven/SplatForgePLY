"""Single-page game-inspired desktop application for SplatForgePLY."""

from __future__ import annotations

import threading
from pathlib import Path
import tkinter as tk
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

        self.title("SplatForgePLY  |  Gaussian Splat Workshop")
        self.geometry("1440x900")
        self.minsize(1120, 720)
        # Fill the available screen on startup while keeping the native
        # title bar and its minimize, maximize/restore, and close buttons.
        self.after(150, self._maximize_window)
        self.configure(fg_color=theme.BG_COLOR)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self.input_path: Path | None = None
        self.glb_bytes: bytes | None = None
        self.is_busy = False
        self._status_pulse = False
        self._action_button_redraw_after: str | None = None

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=1, minsize=0)
        self.grid_rowconfigure(2, weight=0, minsize=104)
        self._build_header()
        self._build_workspace()
        self._build_action_bar()

        # Maximizing changes the available drawable area on some Linux window
        # managers. Redraw the two CTk buttons after that geometry settles.
        self.bind("<Configure>", self._on_app_configure, add="+")
        self.after(500, self._refresh_action_buttons)
        self.after(1000, self._refresh_action_buttons)
        self.btn_convert.bind(
            "<Map>",
            lambda _event: self._schedule_action_button_redraw(),
            add="+",
        )
        self.btn_save.bind(
            "<Map>",
            lambda _event: self._schedule_action_button_redraw(),
            add="+",
        )
        self._animate_status_indicator()

    def _maximize_window(self) -> None:
        """Maximize the window while preserving the native title bar."""
        if not self.winfo_exists():
            return

        # Keep the native minimize, maximize/restore, and close controls.
        try:
            self.state("zoomed")
        except tk.TclError:
            try:
                self.attributes("-zoomed", True)
            except tk.TclError:
                pass

        self._schedule_action_button_redraw()
        # Some Linux window managers finish maximizing after the first idle
        # layout pass, so redraw once more after that transition completes.
        self.after(450, self._refresh_action_buttons)

    def _on_app_configure(self, event: tk.Event) -> None:
        """Redraw action buttons after the top-level window is resized."""
        if event.widget is self:
            self._schedule_action_button_redraw()

    def _schedule_action_button_redraw(self) -> None:
        """Debounce redraws while the window manager changes window geometry."""
        if not hasattr(self, "btn_convert"):
            return

        if self._action_button_redraw_after is not None:
            try:
                self.after_cancel(self._action_button_redraw_after)
            except tk.TclError:
                pass

        self._action_button_redraw_after = self.after(
            140,
            self._refresh_action_buttons,
        )

    def _refresh_action_buttons(self) -> None:
        """Force both CustomTkinter action buttons to paint their idle state."""
        self._action_button_redraw_after = None
        if not self.winfo_exists() or not hasattr(self, "btn_convert"):
            return

        self.btn_convert.configure(
            fg_color=theme.ACCENT_RED,
            hover_color=theme.ACCENT_RED_HOVER,
            border_width=1,
            border_color=theme.ACCENT_RED,
            text_color=theme.TEXT_INVERSE,
            state="disabled" if self.is_busy else "normal",
        )
        self.btn_save.configure(
            fg_color=theme.SURFACE_INSET,
            hover_color=theme.SURFACE_HOVER,
            border_width=1,
            border_color=theme.BORDER_COLOR,
            text_color=theme.TEXT_MAIN,
            text_color_disabled=theme.TEXT_MUTED,
            state="normal" if self.glb_bytes else "disabled",
        )

        # CTkButton draws its visible face on an internal canvas. Calling its
        # draw method after the maximize/resize event avoids waiting for hover.
        for button in (self.btn_convert, self.btn_save):
            draw = getattr(button, "_draw", None)
            if callable(draw):
                try:
                    draw()
                except (tk.TclError, TypeError):
                    pass
            try:
                button.lift()
            except tk.TclError:
                pass

        self.update_idletasks()

    def _build_header(self) -> None:
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, padx=22, pady=(17, 8), sticky="ew")
        header.grid_columnconfigure(1, weight=1)

        brand_line = ctk.CTkFrame(header, fg_color="transparent")
        brand_line.grid(row=0, column=1, sticky="w")
        ctk.CTkLabel(
            brand_line,
            text="SPLATFORGE",
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=23, weight="bold"),
            text_color=theme.TEXT_MAIN,
        ).pack(side="left")
        ctk.CTkLabel(
            brand_line,
            text="PLY",
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=23, weight="bold"),
            text_color=theme.ACCENT_RED,
        ).pack(side="left", padx=(6, 0))

        ctk.CTkLabel(
            header,
            text="GAUSSIAN SPLAT WORKSHOP     /     PLY → MESH → GLB",
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=9, weight="bold"),
            text_color=theme.TEXT_MUTED,
        ).grid(row=1, column=1, pady=(1, 0), sticky="w")

        status_chip = ctk.CTkFrame(
            header,
            fg_color=theme.CARD_RAISED,
            corner_radius=9,
            border_width=1,
            border_color=theme.BORDER_COLOR,
        )
        status_chip.grid(row=0, column=2, rowspan=2, padx=(12, 0), sticky="e")
        self.status_dot = ctk.CTkLabel(
            status_chip,
            text="●",
            text_color=theme.ACCENT_RED,
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self.status_dot.pack(side="left", padx=(12, 5), pady=9)
        self.status_lbl = ctk.CTkLabel(
            status_chip,
            text="SYSTEM READY",
            text_color=theme.TEXT_MAIN,
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=9, weight="bold"),
        )
        self.status_lbl.pack(side="left", padx=(0, 12), pady=9)

        accent = ctk.CTkFrame(header, fg_color=theme.ACCENT_RED, height=2, corner_radius=2)
        accent.grid(row=2, column=0, columnspan=3, pady=(13, 0), sticky="ew")

    def _build_workspace(self) -> None:
        main = ctk.CTkFrame(self, fg_color="transparent")
        main.grid(row=1, column=0, padx=22, pady=(7, 12), sticky="nsew")
        main.grid_columnconfigure(0, weight=7, uniform="workspace")
        main.grid_columnconfigure(1, weight=4, uniform="workspace")
        main.grid_rowconfigure(0, weight=1)

        left = ctk.CTkFrame(main, fg_color="transparent")
        left.grid(row=0, column=0, padx=(0, 10), sticky="nsew")
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(1, weight=1)

        self.drop_zone = DropZone(left, self._on_file_selected)
        self.drop_zone.grid(row=0, column=0, sticky="ew")

        preview_card = ctk.CTkFrame(
            left,
            fg_color=theme.CARD_BG,
            corner_radius=15,
            border_width=1,
            border_color=theme.BORDER_COLOR,
        )
        preview_card.grid(row=1, column=0, pady=(11, 0), sticky="nsew")
        preview_card.grid_columnconfigure(0, weight=1)
        preview_card.grid_rowconfigure(1, weight=1)

        preview_header = ctk.CTkFrame(preview_card, fg_color="transparent")
        preview_header.grid(row=0, column=0, padx=16, pady=(13, 9), sticky="ew")
        preview_header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            preview_header,
            text="03  /  LIVE VIEWPORT",
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=12, weight="bold"),
            text_color=theme.TEXT_MAIN,
        ).grid(row=0, column=0, sticky="w")
        self.mesh_info_label = ctk.CTkLabel(
            preview_header,
            text="NO MESH LOADED",
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=9, weight="bold"),
            text_color=theme.TEXT_MUTED,
        )
        self.mesh_info_label.grid(row=0, column=1, padx=(8, 12), sticky="e")
        self.rotate_button = ctk.CTkButton(
            preview_header,
            text="ROTATE 90°",
            width=92,
            height=27,
            corner_radius=7,
            fg_color=theme.SURFACE_INSET,
            hover_color=theme.SURFACE_HOVER,
            border_width=1,
            border_color=theme.BORDER_COLOR,
            text_color=theme.TEXT_MUTED,
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=9, weight="bold"),
            command=lambda: self.preview.rotate_90(),
        )
        self.rotate_button.grid(row=0, column=2, sticky="e")

        viewport_frame = ctk.CTkFrame(
            preview_card,
            fg_color=theme.VIEWPORT_BG,
            corner_radius=10,
            border_width=1,
            border_color=theme.BORDER_SOFT,
        )
        viewport_frame.grid(row=1, column=0, padx=13, pady=(0, 13), sticky="nsew")
        viewport_frame.grid_columnconfigure(0, weight=1)
        viewport_frame.grid_rowconfigure(0, weight=1)
        self.preview = PreviewCanvas(viewport_frame)
        self.preview.grid(row=0, column=0, sticky="nsew", padx=1, pady=1)

        self.settings = SettingsPanel(main)
        self.settings.grid(row=0, column=1, padx=(10, 0), sticky="nsew")

    def _build_action_bar(self) -> None:
        bar = ctk.CTkFrame(
            self,
            fg_color=theme.CARD_BG,
            corner_radius=14,
            border_width=1,
            border_color=theme.BORDER_COLOR,
        )
        bar.grid(row=2, column=0, padx=22, pady=(0, 17), sticky="ew")
        bar.grid_columnconfigure(0, weight=1)

        info = ctk.CTkFrame(bar, fg_color="transparent")
        info.grid(row=0, column=0, padx=16, pady=11, sticky="ew")
        info.grid_columnconfigure(0, weight=1)
        self.activity_label = ctk.CTkLabel(
            info,
            text="AWAITING SOURCE FILE",
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=10, weight="bold"),
            text_color=theme.TEXT_MAIN,
            anchor="w",
        )
        self.activity_label.grid(row=0, column=0, sticky="w")
        self.activity_detail = ctk.CTkLabel(
            info,
            text="Choose a PLY source, tune the control deck, then build your GLB.",
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=9),
            text_color=theme.TEXT_MUTED,
            anchor="w",
        )
        self.activity_detail.grid(row=1, column=0, pady=(2, 5), sticky="w")
        self.progressbar = ctk.CTkProgressBar(
            info,
            height=5,
            corner_radius=4,
            fg_color=theme.SURFACE_INSET,
            progress_color=theme.ACCENT_RED,
            mode="indeterminate",
        )
        self.progressbar.grid(row=2, column=0, sticky="ew")
        self.progressbar.set(0)

        actions = ctk.CTkFrame(bar, fg_color="transparent")
        actions.grid(row=0, column=1, padx=(10, 14), pady=11, sticky="e")

        # Keep both actions as CustomTkinter buttons, matching the rest of the
        # interface. Their idle colors are explicit and redrawn after maximize.
        self.btn_convert = ctk.CTkButton(
            actions,
            text="BUILD GLB",
            width=150,
            height=43,
            corner_radius=9,
            fg_color=theme.ACCENT_RED,
            hover_color=theme.ACCENT_RED_HOVER,
            border_width=1,
            border_color=theme.ACCENT_RED,
            text_color=theme.TEXT_INVERSE,
            font=ctk.CTkFont(
                family=theme.FONT_FAMILY,
                size=11,
                weight="bold",
            ),
            state="normal",
            command=self._generate,
        )
        self.btn_convert.grid(
            row=0,
            column=0,
            padx=(0, 8),
        )

        self.btn_save = ctk.CTkButton(
            actions,
            text="EXPORT GLB",
            width=130,
            height=43,
            corner_radius=9,
            fg_color=theme.SURFACE_INSET,
            hover_color=theme.SURFACE_HOVER,
            border_width=1,
            border_color=theme.BORDER_COLOR,
            text_color=theme.TEXT_MAIN,
            text_color_disabled=theme.TEXT_MUTED,
            font=ctk.CTkFont(
                family=theme.FONT_FAMILY,
                size=11,
                weight="bold",
            ),
            state="disabled",
            command=self._save,
        )
        self.btn_save.grid(row=0, column=1)

    def _on_file_selected(self, path: Path) -> None:
        """Select a source and invalidate any previous conversion."""
        if self.is_busy:
            return
        self.input_path = path
        self.glb_bytes = None
        self.btn_save.configure(
            state="disabled",
            text_color=theme.TEXT_MUTED,
            fg_color=theme.SURFACE_INSET,
        )
        self._schedule_action_button_redraw()
        self.status_lbl.configure(text="SOURCE LOADED")
        self.mesh_info_label.configure(text="SOURCE READY")
        self.activity_label.configure(text="SOURCE FILE LOCKED IN")
        self.activity_detail.configure(text=path.name)
        self.preview.clear()

    def _set_busy(self, busy: bool) -> None:
        self.is_busy = busy
        self.btn_convert.configure(
            state=tk.DISABLED if busy else tk.NORMAL,
            text="BUILDING..." if busy else (
                "REBUILD GLB" if self.glb_bytes else "BUILD GLB"
            ),
        )
        if busy:
            self.btn_save.configure(state="disabled", fg_color=theme.SURFACE_INSET)
            self.progressbar.start()
        else:
            self.progressbar.stop()
            self.progressbar.set(0)

        self._schedule_action_button_redraw()

    def _generate(self) -> None:
        """Run conversion outside Tk's event loop."""
        if self.is_busy:
            return
        if self.input_path is None:
            messagebox.showinfo(
                "Source required",
                "Choose or drop a Gaussian-splat .ply file before building.",
            )
            return

        source_path = self.input_path
        options = self.settings.get_options()
        self.glb_bytes = None
        self._set_busy(True)
        self.status_lbl.configure(text="BUILD IN PROGRESS")
        self.activity_label.configure(text="RECONSTRUCTING MODEL")
        device = options["device"].upper()
        if options["mode"] == "bake":
            texture_note = f"{options['texture_size']:,}px texture"
        else:
            texture_note = "vertex-color output"
        self.activity_detail.configure(
            text=f"{device} backend  ·  {options['voxel_resolution']}³ volume  ·  {texture_note}"
        )

        def worker() -> None:
            try:
                result = convert(source_path, output_path=None, **options)
                self.after(0, self._on_success, *result)
            except Exception as exc:
                try:
                    self.after(0, self._on_error, str(exc))
                except tk.TclError:
                    pass

        threading.Thread(target=worker, daemon=True).start()

    def _on_success(self, glb_bytes, vertices, faces, colors) -> None:
        self._set_busy(False)
        self.glb_bytes = glb_bytes
        self.btn_convert.configure(text="REBUILD GLB")
        self.btn_save.configure(
            state="normal",
            text_color=theme.TEXT_MAIN,
        )
        self._schedule_action_button_redraw()
        self.preview.set_mesh(vertices, faces, colors)
        self.mesh_info_label.configure(text=f"{len(vertices):,} VERTS  /  {len(faces):,} FACES")
        self.status_lbl.configure(text="BUILD COMPLETE")
        self.activity_label.configure(text="MODEL BUILD COMPLETE")
        size_mb = len(glb_bytes) / (1024 * 1024)
        self.activity_detail.configure(
            text=f"{len(vertices):,} vertices  ·  {len(faces):,} faces  ·  GLB {size_mb:.1f} MB"
        )

    def _on_error(self, message: str) -> None:
        self._set_busy(False)
        self.glb_bytes = None
        self.btn_save.configure(
            state="disabled",
            fg_color=theme.SURFACE_INSET,
            text_color=theme.TEXT_MUTED,
        )
        self._schedule_action_button_redraw()
        self.status_lbl.configure(text="BUILD FAILED")
        self.activity_label.configure(text="CONVERSION FAILED")
        self.activity_detail.configure(text="Review the error details and adjust the settings.")
        messagebox.showerror("SplatForgePLY build failed", message)

    def _save(self) -> None:
        """Save the most recently generated GLB file."""
        if not self.glb_bytes or self.input_path is None:
            return

        destination = filedialog.asksaveasfilename(
            title="Export GLB model",
            initialfile=self.input_path.with_suffix(".glb").name,
            filetypes=[("GLB models", "*.glb")],
            defaultextension=".glb",
        )
        if not destination:
            return

        try:
            Path(destination).write_bytes(self.glb_bytes)
        except OSError as exc:
            messagebox.showerror("Export failed", str(exc))
            return

        self.status_lbl.configure(text="EXPORT COMPLETE")
        self.activity_label.configure(text="GLB EXPORTED")
        self.activity_detail.configure(text=Path(destination).name)

    def _animate_status_indicator(self) -> None:
        """Give the status indicator a restrained red pulse."""
        self._status_pulse = not self._status_pulse
        color = theme.ACCENT_RED if self._status_pulse else theme.ACCENT_RED_DARK
        self.status_dot.configure(text_color=color)
        self.after(700, self._animate_status_indicator)

    def _on_close(self) -> None:
        """Stop scheduled UI animation and close the window cleanly."""
        if self._action_button_redraw_after is not None:
            try:
                self.after_cancel(self._action_button_redraw_after)
            except tk.TclError:
                pass
        try:
            self.preview.close()
        except (AttributeError, tk.TclError):
            pass
        self.destroy()


def main() -> None:
    """Launch the SplatForgePLY desktop application."""
    App().mainloop()


if __name__ == "__main__":
    main()
