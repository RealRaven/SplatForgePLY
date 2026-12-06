"""Modern, dark-mode GUI for SplatForgePLY using CustomTkinter."""

from __future__ import annotations

import threading
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

from splatforgeply import convert

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    HAS_DND = True
except ImportError:
    HAS_DND = False

# Set the modern dark theme
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class App(ctk.CTk, TkinterDnD.DnDWrapper):
    def __init__(self) -> None:
        super().__init__()
        self.TkdndVersion = TkinterDnD._require(self)

        self.title("SplatForgePLY")
        self.geometry("680x720")
        self.resizable(False, False)

        self.input_path: Path | None = None
        self.output_path: Path | None = None
        self.is_converting = False

        self._build_ui()

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)

        # --- Header ---
        header_frame = ctk.CTkFrame(self, fg_color="transparent")
        header_frame.grid(row=0, column=0, pady=(20, 10), padx=30, sticky="ew")
        
        ctk.CTkLabel(
            header_frame, text="SplatForgePLY",
            font=ctk.CTkFont(size=28, weight="bold"),
        ).pack()
        ctk.CTkLabel(
            header_frame, text="Convert 3D Gaussian Splatting PLY to GLB",
            font=ctk.CTkFont(size=14), text_color="gray60",
        ).pack(pady=(0, 5))

        # --- Drop Zone ---
        self.drop_zone = ctk.CTkFrame(
            self, height=140, corner_radius=12, 
            border_width=2, border_color="#3a3a3a", fg_color="#2b2b2b"
        )
        self.drop_zone.grid(row=1, column=0, padx=30, pady=15, sticky="ew")
        self.drop_zone.grid_propagate(False)

        default_text = (
            "Drag & drop a .ply file here\n(or click to browse)"
            if HAS_DND else
            "Click to select a .ply file\n(Install tkinterdnd2 for drag & drop)"
        )
        self.drop_label = ctk.CTkLabel(
            self.drop_zone, text=default_text,
            font=ctk.CTkFont(size=15), text_color="gray50"
        )
        self.drop_label.place(relx=0.5, rely=0.5, anchor="center")

        # Bindings for Drop Zone
        self.drop_label.bind("<Button-1>", lambda e: self._browse())
        self.drop_zone.bind("<Button-1>", lambda e: self._browse())
        
        if HAS_DND:
            self.drop_zone.drop_target_register(DND_FILES)
            self.drop_zone.dnd_bind("<<Drop>>", self._on_drop)
            self.drop_label.drop_target_register(DND_FILES)
            self.drop_label.dnd_bind("<<Drop>>", self._on_drop)

        # --- Export Mode ---
        mode_frame = ctk.CTkFrame(self, fg_color="transparent")
        mode_frame.grid(row=2, column=0, padx=30, pady=5, sticky="ew")
        
        ctk.CTkLabel(
            mode_frame, text="Export Mode", font=ctk.CTkFont(weight="bold")
        ).pack(anchor="w", pady=(0, 5))

        self.mode_var = ctk.StringVar(value="bake")
        ctk.CTkRadioButton(
            mode_frame, text="Baked Texture (Universal, Blender-Ready)",
            variable=self.mode_var, value="bake", command=self._update_ui
        ).pack(anchor="w", pady=3)
        ctk.CTkRadioButton(
            mode_frame, text="Vertex Colors (Fast, Small File)",
            variable=self.mode_var, value="vertex", command=self._update_ui
        ).pack(anchor="w", pady=3)

        # --- Settings ---
        settings_frame = ctk.CTkFrame(self, fg_color="transparent")
        settings_frame.grid(row=3, column=0, padx=30, pady=10, sticky="ew")
        settings_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(settings_frame, text="Voxel Resolution:").grid(row=0, column=0, sticky="w")
        self.res_slider = ctk.CTkSlider(
            settings_frame, from_=32, to=256, number_of_steps=28, command=self._on_res_change
        )
        self.res_slider.set(128)
        self.res_slider.grid(row=0, column=1, padx=15, sticky="ew")
        self.res_val = ctk.CTkLabel(settings_frame, text="128", width=40)
        self.res_val.grid(row=0, column=2, sticky="e")

        ctk.CTkLabel(settings_frame, text="Texture Size:").grid(row=1, column=0, sticky="w", pady=(10, 0))
        self.tex_slider = ctk.CTkSlider(
            settings_frame, from_=256, to=4096, number_of_steps=15, command=self._on_tex_change
        )
        self.tex_slider.set(1024)
        self.tex_slider.grid(row=1, column=1, padx=15, pady=(10, 0), sticky="ew")
        self.tex_val = ctk.CTkLabel(settings_frame, text="1024", width=40)
        self.tex_val.grid(row=1, column=2, sticky="e", pady=(10, 0))

        # --- Output Path ---
        out_frame = ctk.CTkFrame(self, fg_color="transparent")
        out_frame.grid(row=4, column=0, padx=30, pady=10, sticky="ew")
        out_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(out_frame, text="Save As:").grid(row=0, column=0, sticky="w")
        self.out_entry = ctk.CTkEntry(out_frame, placeholder_text="Select output file...")
        self.out_entry.grid(row=0, column=1, padx=10, sticky="ew")
        
        self.browse_out_btn = ctk.CTkButton(
            out_frame, text="Browse", width=70, 
            fg_color="gray30", hover_color="gray40", command=self._browse_output
        )
        self.browse_out_btn.grid(row=0, column=2)

        # --- Convert Button ---
        self.btn = ctk.CTkButton(
            self, text="Convert to GLB", height=45,
            font=ctk.CTkFont(size=16, weight="bold"),
            fg_color="#2e7d32", hover_color="#1b5e20",
            command=self._start
        )
        self.btn.grid(row=5, column=0, padx=30, pady=(20, 10), sticky="ew")

        # --- Status ---
        self.status = ctk.CTkLabel(
            self, text="Ready.", text_color="gray50"
        )
        self.status.grid(row=6, column=0, padx=30, pady=(0, 20), sticky="ew")

        self._update_ui()

    # ------------------------------------------------------------------
    # UI Helpers
    # ------------------------------------------------------------------
    def _on_res_change(self, value):
        self.res_val.configure(text=str(int(value)))

    def _on_tex_change(self, value):
        self.tex_val.configure(text=str(int(value)))

    def _update_ui(self) -> None:
        is_bake = self.mode_var.get() == "bake"
        state = "normal" if is_bake else "disabled"
        self.tex_slider.configure(state=state)
        self.tex_val.configure(text_color=("gray10", "gray90") if is_bake else "gray50")

    def _browse(self) -> None:
        p = filedialog.askopenfilename(filetypes=[("PLY Files", "*.ply")])
        if p:
            self._set_input(Path(p))

    def _browse_output(self) -> None:
        initial_dir = self.input_path.parent if self.input_path else None
        initial_file = self.input_path.with_suffix(".glb").name if self.input_path else "output.glb"
        
        p = filedialog.asksaveasfilename(
            initialdir=initial_dir,
            initialfile=initial_file,
            filetypes=[("GLB Files", "*.glb")],
            defaultextension=".glb"
        )
        if p:
            self.output_path = Path(p)
            self.out_entry.delete(0, "end")
            self.out_entry.insert(0, str(self.output_path))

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
        self.output_path = path.with_suffix(".glb")
        
        self.drop_label.configure(text=f"Selected: {path.name}", text_color="#4CAF50")
        
        self.out_entry.delete(0, "end")
        self.out_entry.insert(0, str(self.output_path))
        
        self.status.configure(text="Ready to convert.", text_color="gray50")

    def _start(self) -> None:
        if self.is_converting:
            return
        
        if not self.input_path or not self.input_path.exists():
            messagebox.showerror("Error", "Please select a valid PLY file first.")
            return

        out_str = self.out_entry.get().strip()
        if not out_str:
            messagebox.showerror("Error", "Please specify an output path.")
            return
        self.output_path = Path(out_str)

        self.is_converting = True
        self.btn.configure(state="disabled", text="Converting...", fg_color="gray30")
        self.status.configure(text="Processing (this may take a minute)...", text_color="orange")

        mode = self.mode_var.get()
        res = int(self.res_slider.get())
        tex = int(self.tex_slider.get())
        out_path = self.output_path

        def worker() -> None:
            try:
                convert(
                    self.input_path, out_path,
                    mode=mode, voxel_resolution=res, texture_size=tex,
                )
                self.after(0, self._on_success, out_path)
            except Exception as e:
                self.after(0, self._on_error, str(e))

        threading.Thread(target=worker, daemon=True).start()

    def _on_success(self, out_path: Path) -> None:
        self.is_converting = False
        self.btn.configure(state="normal", text="Convert to GLB", fg_color="#2e7d32")
        self.status.configure(text=f"Saved: {out_path.name}", text_color="#4CAF50")
        messagebox.showinfo("Success", f"Conversion complete!\n\nSaved to:\n{out_path}")

    def _on_error(self, msg: str) -> None:
        self.is_converting = False
        self.btn.configure(state="normal", text="Convert to GLB", fg_color="#2e7d32")
        self.status.configure(text="Error occurred.", text_color="#F44336")
        messagebox.showerror("Conversion Failed", msg)


def main() -> None:
    app = App()
    app.mainloop()

if __name__ == "__main__":
    main()