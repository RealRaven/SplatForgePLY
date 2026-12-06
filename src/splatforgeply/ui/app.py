"""Tkinter-based desktop GUI with drag-and-drop support.

Uses `tkinterdnd2` if available for true OS-level drag-and-drop, but
falls back gracefully to a click-to-browse file picker if the optional
dependency is not installed.
"""

from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

from splatforgeply import convert

# Optional drag-and-drop support
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    HAS_DND = True
except ImportError:
    HAS_DND = False


class App:
    def __init__(self) -> None:
        self.root = TkinterDnD.Tk() if HAS_DND else tk.Tk()
        self.root.title("SplatForgePLY")
        
        # Increased height to 680 and allowed vertical resizing
        self.root.geometry("560x680")
        self.root.resizable(False, True)
        self.root.minsize(560, 650)
        self.root.configure(bg="#f5f5f5")

        self.input_path: Path | None = None
        self.is_converting = False

        self._build_ui()

    def _build_ui(self) -> None:
        # Title
        tk.Label(
            self.root, text="SplatForgePLY",
            font=("Helvetica", 20, "bold"), bg="#f5f5f5",
        ).pack(pady=(15, 2))
        tk.Label(
            self.root, text="Convert 3D Gaussian Splatting PLY to GLB",
            font=("Helvetica", 11), fg="#666", bg="#f5f5f5",
        ).pack(pady=(0, 10))

        # Drop Zone
        self.zone_frame = tk.Frame(
            self.root, bg="#ffffff", bd=2, relief="groove"
        )
        self.zone_frame.pack(fill="x", padx=25, pady=10, ipady=30)

        default_text = (
            "Drag & drop a .ply file here\n(or click to browse)"
            if HAS_DND else
            "Click to select a .ply file\n(Install tkinterdnd2 for drag & drop)"
        )
        self.zone_label = tk.Label(
            self.zone_frame, text=default_text,
            bg="#ffffff", fg="#888", font=("Helvetica", 12),
        )
        self.zone_label.pack(expand=True)

        self.zone_label.bind("<Button-1>", lambda e: self._browse())
        self.zone_frame.bind("<Button-1>", lambda e: self._browse())

        if HAS_DND:
            self.zone_frame.drop_target_register(DND_FILES)
            self.zone_frame.dnd_bind("<<Drop>>", self._on_drop)
            self.zone_label.drop_target_register(DND_FILES)
            self.zone_label.dnd_bind("<<Drop>>", self._on_drop)

        # Mode selection
        mode_frame = tk.LabelFrame(
            self.root, text="Export Mode",
            font=("Helvetica", 10, "bold"), bg="#f5f5f5", padx=10, pady=5
        )
        mode_frame.pack(fill="x", padx=25, pady=5)

        self.mode_var = tk.StringVar(value="bake")
        tk.Radiobutton(
            mode_frame, text="Baked Texture (Universal, Blender-Ready)",
            variable=self.mode_var, value="bake", bg="#f5f5f5",
            command=self._update_ui,
        ).pack(anchor="w", pady=2)
        tk.Radiobutton(
            mode_frame, text="Vertex Colors (Fast, Small File)",
            variable=self.mode_var, value="vertex", bg="#f5f5f5",
            command=self._update_ui,
        ).pack(anchor="w", pady=2)

        # Settings
        settings_frame = tk.Frame(self.root, bg="#f5f5f5")
        settings_frame.pack(fill="x", padx=25, pady=5)
        settings_frame.columnconfigure(1, weight=1)

        tk.Label(
            settings_frame, text="Voxel Resolution:", bg="#f5f5f5", font=("Helvetica", 10)
        ).grid(row=0, column=0, sticky="w")
        self.res_var = tk.IntVar(value=128)
        self.res_scale = tk.Scale(
            settings_frame, from_=32, to=256, orient="horizontal",
            variable=self.res_var, showvalue=True, resolution=8,
            bg="#f5f5f5", bd=0, highlightthickness=0,
        )
        self.res_scale.grid(row=0, column=1, sticky="ew", padx=10)

        tk.Label(
            settings_frame, text="Texture Size:", bg="#f5f5f5", font=("Helvetica", 10)
        ).grid(row=1, column=0, sticky="w", pady=(5, 0))
        self.tex_var = tk.IntVar(value=1024)
        self.tex_scale = tk.Scale(
            settings_frame, from_=256, to=4096, orient="horizontal",
            variable=self.tex_var, showvalue=True, resolution=256,
            bg="#f5f5f5", bd=0, highlightthickness=0,
        )
        self.tex_scale.grid(row=1, column=1, sticky="ew", padx=10, pady=(5, 0))

        # Convert Button
        self.btn = tk.Button(
            self.root, text="Convert to GLB",
            font=("Helvetica", 13, "bold"), bg="#4CAF50", fg="white",
            activebackground="#45a049", activeforeground="white",
            relief="flat", command=self._start,
        )
        # Moved pady to 15 so it fits nicely without getting pushed off screen
        self.btn.pack(fill="x", padx=25, pady=15, ipady=6)

        # Status
        self.status = tk.Label(
            self.root, text="Ready.", fg="#888", bg="#f5f5f5"
        )
        self.status.pack(pady=5)

        self._update_ui()

    def _update_ui(self) -> None:
        state = "normal" if self.mode_var.get() == "bake" else "disabled"
        color = "#000" if state == "normal" else "#aaa"
        self.tex_scale.config(state=state, fg=color)

    def _browse(self) -> None:
        p = filedialog.askopenfilename(filetypes=[("PLY Files", "*.ply")])
        if p:
            self._set_input(Path(p))

    def _on_drop(self, event) -> None:
        raw = event.data
        if raw.startswith("{") and raw.endswith("}"):
            raw = raw[1:-1]
        p = Path(raw)
        if p.suffix.lower() == ".ply":
            self._set_input(p)
        else:
            messagebox.showwarning("Invalid File", "Please drop a .ply file.")

    def _set_input(self, path: Path) -> None:
        self.input_path = path
        self.zone_label.config(text=f"Selected: {path.name}", fg="#333")
        self.status.config(
            text=f"Output will be: {path.with_suffix('.glb').name}", fg="#888"
        )

    def _start(self) -> None:
        if self.is_converting:
            return
        if not self.input_path or not self.input_path.exists():
            messagebox.showerror("Error", "Please select a valid PLY file first.")
            return

        self.is_converting = True
        self.btn.config(state="disabled", text="Converting...", bg="#ccc")
        self.status.config(text="Processing (this may take a minute)...", fg="orange")

        out_path = self.input_path.with_suffix(".glb")
        mode = self.mode_var.get()
        res = self.res_var.get()
        tex = self.tex_var.get()

        def worker() -> None:
            try:
                convert(
                    self.input_path, out_path,
                    mode=mode, voxel_resolution=res, texture_size=tex,
                )
                self.root.after(0, self._on_success, out_path)
            except Exception as e:
                self.root.after(0, self._on_error, str(e))

        threading.Thread(target=worker, daemon=True).start()

    def _on_success(self, out_path: Path) -> None:
        self.is_converting = False
        self.btn.config(state="normal", text="Convert to GLB", bg="#4CAF50")
        self.status.config(text=f"Saved: {out_path.name}", fg="green")
        messagebox.showinfo(
            "Success", f"Conversion complete!\n\nSaved to:\n{out_path}"
        )

    def _on_error(self, msg: str) -> None:
        self.is_converting = False
        self.btn.config(state="normal", text="Convert to GLB", bg="#4CAF50")
        self.status.config(text="Error occurred.", fg="red")
        messagebox.showerror("Conversion Failed", msg)

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    """Entry point for the GUI."""
    App().run()


if __name__ == "__main__":
    main()