"""Main Dashboard Application."""
import threading
from pathlib import Path
from tkinter import messagebox, filedialog

import customtkinter as ctk
from tkinterdnd2 import TkinterDnD

from splatforgeply import convert
from splatforgeply.ui import theme
from splatforgeply.ui.widgets.drop_zone import DropZone
from splatforgeply.ui.widgets.settings import SettingsPanel
from splatforgeply.ui.widgets.preview import PreviewCanvas
from splatforgeply.core.autotune import auto_tune

ctk.set_appearance_mode("Dark")


class App(ctk.CTk, TkinterDnD.DnDWrapper):
    def __init__(self) -> None:
        super().__init__()
        self.TkdndVersion = TkinterDnD._require(self)

        self.title("SplatForgePLY Dashboard")
        self.geometry("1200x800")
        self.minsize(1024, 700)
        self.resizable(True, True)
        self.configure(fg_color=theme.BG_COLOR)

        self.input_path: Path | None = None
        self.glb_bytes: bytes | None = None
        self.is_busy = False

        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Header
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, columnspan=2, padx=30, pady=(20, 10), sticky="ew")
        ctk.CTkLabel(
            header,
            text="SplatForge",
            font=ctk.CTkFont(size=28, weight="bold"),
            text_color=theme.TEXT_MAIN,
        ).pack(side="left")
        ctk.CTkLabel(
            header,
            text="PLY",
            font=ctk.CTkFont(size=28, weight="bold"),
            text_color=theme.ACCENT_PINK,
        ).pack(side="left", padx=(2, 0))
        self.status_lbl = ctk.CTkLabel(
            header,
            text="● System Ready",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=theme.ACCENT_CYAN,
        )
        self.status_lbl.pack(side="right", pady=8)

        # Left Column (Input & Preview)
        left_frame = ctk.CTkFrame(self, fg_color="transparent")
        left_frame.grid(row=1, column=0, padx=(30, 15), pady=10, sticky="nsew")

        self.drop_zone = DropZone(left_frame, self._on_file_selected)
        self.drop_zone.pack(fill="x")

        self.preview = PreviewCanvas(left_frame)
        self.preview.pack(fill="both", expand=True, pady=(15, 0))

        ctk.CTkButton(
            left_frame,
            text="Rotate Preview 90°",
            fg_color="transparent",
            border_width=1,
            text_color=theme.TEXT_MUTED,
            command=self.preview.rotate_90,
        ).pack(pady=(5, 0))

        # Right Column (Settings)
        self.settings = SettingsPanel(self)
        self.settings.grid(row=1, column=1, padx=(15, 30), pady=10, sticky="nsew")

        # Bottom Actions
        action_frame = ctk.CTkFrame(self, fg_color="transparent")
        action_frame.grid(row=2, column=0, columnspan=2, padx=30, pady=(10, 20), sticky="ew")
        for column in range(3):
            action_frame.grid_columnconfigure(column, weight=1)

        self.btn_autotune = ctk.CTkButton(
            action_frame,
            text="✨ AUTO-TUNE (AI)",
            height=50,
            font=ctk.CTkFont(size=16, weight="bold"),
            fg_color=theme.ACCENT_CYAN,
            hover_color="#00b3cc",
            text_color="#000000",
            command=self._auto_tune,
        )
        self.btn_autotune.grid(row=0, column=0, padx=(0, 10), sticky="ew")

        self.btn_convert = ctk.CTkButton(
            action_frame,
            text="GENERATE PREVIEW",
            height=50,
            font=ctk.CTkFont(size=16, weight="bold"),
            fg_color=theme.ACCENT_PURPLE,
            hover_color="#5a00cc",
            command=self._generate,
        )
        self.btn_convert.grid(row=0, column=1, padx=10, sticky="ew")

        self.btn_save = ctk.CTkButton(
            action_frame,
            text="SAVE GLB TO DISK",
            height=50,
            font=ctk.CTkFont(size=16, weight="bold"),
            fg_color=theme.ACCENT_PINK,
            hover_color="#cc0066",
            state="disabled",
            command=self._save,
        )
        self.btn_save.grid(row=0, column=2, padx=(10, 0), sticky="ew")

    def _on_file_selected(self, path: Path):
        self.input_path = path
        self.btn_save.configure(state="disabled")

    def _auto_tune(self):
        """Run the AI optimization loop to find the best settings."""
        if self.is_busy or not self.input_path:
            return

        self.is_busy = True
        self.btn_autotune.configure(state="disabled", text="🤖 THINKING...")
        self.btn_convert.configure(state="disabled")
        self.btn_save.configure(state="disabled")
        self.status_lbl.configure(
            text="● Auto-tuning parameters...",
            text_color=theme.ACCENT_PINK,
        )

        def worker():
            try:
                best_params = auto_tune(str(self.input_path))
                self.after(0, self._on_autotune_success, best_params)
            except Exception as e:
                self.after(0, self._on_error, str(e))
                self.after(
                    0,
                    lambda: self.btn_autotune.configure(
                        state="normal",
                        text="✨ AUTO-TUNE (AI)",
                    ),
                )

        threading.Thread(target=worker, daemon=True).start()

    def _on_autotune_success(self, best_params):
        """Apply the AI-selected settings and generate a preview."""
        resolution = int(best_params.get("voxel_resolution", 576))
        opacity_threshold = float(best_params.get("opacity_threshold", 0.05))
        mesh_smoothing = int(best_params.get("mesh_smoothing", 1))

        self.settings.res_slider.set(resolution)
        self.settings.res_val.configure(text=f"{resolution}³")

        # Auto-tune now reports the surface opacity threshold.
        self.settings.level_slider.set(opacity_threshold)
        self.settings.level_val.configure(text=f"{opacity_threshold:.2f}")

        self.settings.mesh_smooth_slider.set(mesh_smoothing)
        self.settings.mesh_smooth_val.configure(text=str(mesh_smoothing))

        self.btn_autotune.configure(state="normal", text="✨ AUTO-TUNE (AI)")
        self.status_lbl.configure(
            text="● AI Tuning Complete! Generating...",
            text_color=theme.ACCENT_CYAN,
        )

        # Trigger generation automatically with the new settings.
        self.is_busy = False
        self._generate()

    def _generate(self):
        if self.is_busy or not self.input_path:
            return

        self.is_busy = True
        self.btn_convert.configure(state="disabled", text="PROCESSING...")
        self.btn_autotune.configure(state="disabled")
        self.btn_save.configure(state="disabled")
        self.status_lbl.configure(text="● Generating...", text_color=theme.ACCENT_PINK)

        opts = self.settings.get_options()

        def worker():
            try:
                glb_bytes, verts, faces, colors = convert(
                    self.input_path,
                    output_path=None,
                    **opts,
                )
                self.after(0, self._on_success, glb_bytes, verts, faces, colors)
            except Exception as e:
                self.after(0, self._on_error, str(e))

        threading.Thread(target=worker, daemon=True).start()

    def _on_success(self, glb_bytes, verts, faces, colors):
        self.is_busy = False
        self.glb_bytes = glb_bytes
        self.btn_convert.configure(state="normal", text="REGENERATE PREVIEW")
        self.btn_autotune.configure(state="normal")
        self.btn_save.configure(state="normal")
        if self.settings.save_steps_var.get():
            steps_path = self.input_path.with_name(f"{self.input_path.stem}_steps")
            status = f"● Preview Ready · Steps saved: {steps_path.name}"
        else:
            status = "● Preview Ready"
        self.status_lbl.configure(text=status, text_color=theme.ACCENT_CYAN)
        self.preview.set_mesh(verts, faces, colors)

    def _on_error(self, msg):
        self.is_busy = False
        self.btn_convert.configure(state="normal", text="GENERATE PREVIEW")
        self.btn_autotune.configure(state="normal", text="✨ AUTO-TUNE (AI)")
        self.status_lbl.configure(text="● Error Occurred", text_color="#FF3B30")
        messagebox.showerror("Generation Failed", msg)

    def _save(self):
        if not self.glb_bytes:
            return

        p = filedialog.asksaveasfilename(
            initialfile=self.input_path.with_suffix(".glb").name,
            filetypes=[("GLB Files", "*.glb")],
            defaultextension=".glb",
        )
        if p:
            with open(p, "wb") as f:
                f.write(self.glb_bytes)
            self.status_lbl.configure(
                text=f"● Saved to {Path(p).name}",
                text_color=theme.ACCENT_CYAN,
            )
            messagebox.showinfo("Saved", f"Successfully saved to:\n{p}")


def main() -> None:
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
