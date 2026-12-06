"""Neon Dashboard UI with Tabbed Controls."""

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

# --- Palette ---
BG_COLOR = "#0B0914"
CARD_BG = "#161224"
BORDER_COLOR = "#2D2445"
TEXT_MAIN = "#FFFFFF"
TEXT_MUTED = "#8B85A1"
ACCENT_PINK = "#FF007F"
ACCENT_CYAN = "#00F0FF"
ACCENT_PURPLE = "#7000FF"

ctk.set_appearance_mode("Dark")


class App(ctk.CTk, TkinterDnD.DnDWrapper):
    def __init__(self) -> None:
        super().__init__()
        self.TkdndVersion = TkinterDnD._require(self)

        self.title("SplatForgePLY Dashboard")
        self.geometry("1980x1080")
        self.resizable(False, False)
        self.configure(fg_color=BG_COLOR)

        self.input_path: Path | None = None
        self.output_path: Path | None = None
        self.is_converting = False

        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self._build_ui()

    def _build_ui(self) -> None:
        # --- Top Header ---
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, columnspan=2, padx=30, pady=(25, 10), sticky="ew")
        
        ctk.CTkLabel(
            header, text="SplatForge", 
            font=ctk.CTkFont(size=28, weight="bold"), text_color=TEXT_MAIN
        ).pack(side="left")
        ctk.CTkLabel(
            header, text="PLY", 
            font=ctk.CTkFont(size=28, weight="bold"), text_color=ACCENT_PINK
        ).pack(side="left", padx=(2, 0))

        self.top_status = ctk.CTkLabel(
            header, text="● System Ready", 
            font=ctk.CTkFont(size=12, weight="bold"), text_color=ACCENT_CYAN
        )
        self.top_status.pack(side="right", pady=8)

        # --- Left Card (Input) ---
        left_card = ctk.CTkFrame(self, fg_color=CARD_BG, corner_radius=16, border_width=1, border_color=BORDER_COLOR)
        left_card.grid(row=1, column=0, padx=(30, 15), pady=10, sticky="nsew")
        
        ctk.CTkLabel(
            left_card, text="1. Input Source", 
            font=ctk.CTkFont(size=14, weight="bold"), text_color=TEXT_MUTED
        ).pack(anchor="w", padx=20, pady=(20, 10))

        self.drop_zone = ctk.CTkFrame(
            left_card, height=200, corner_radius=12, 
            fg_color="#1E1833", border_width=2, border_color=ACCENT_PURPLE
        )
        self.drop_zone.pack(fill="x", padx=20, pady=10)
        self.drop_zone.pack_propagate(False)

        drop_text = "Drop .ply here\nor click to browse" if HAS_DND else "Click to browse"
        self.drop_label = ctk.CTkLabel(
            self.drop_zone, text=drop_text, font=ctk.CTkFont(size=15), text_color=TEXT_MUTED
        )
        self.drop_label.place(relx=0.5, rely=0.5, anchor="center")

        self.drop_label.bind("<Button-1>", lambda e: self._browse())
        self.drop_zone.bind("<Button-1>", lambda e: self._browse())
        
        if HAS_DND:
            self.drop_zone.drop_target_register(DND_FILES)
            self.drop_zone.dnd_bind("<<Drop>>", self._on_drop)
            self.drop_label.drop_target_register(DND_FILES)
            self.drop_label.dnd_bind("<<Drop>>", self._on_drop)

        self.file_info = ctk.CTkLabel(left_card, text="No file selected", text_color=TEXT_MUTED)
        self.file_info.pack(pady=(5, 20))

        # --- Right Card (Parameters via Tabview) ---
        right_card = ctk.CTkFrame(self, fg_color=CARD_BG, corner_radius=16, border_width=1, border_color=BORDER_COLOR)
        right_card.grid(row=1, column=1, padx=(15, 30), pady=10, sticky="nsew")

        ctk.CTkLabel(
            right_card, text="2. Parameters", 
            font=ctk.CTkFont(size=14, weight="bold"), text_color=TEXT_MUTED
        ).pack(anchor="w", padx=20, pady=(20, 5))

        # Use Tabview to hold all the sliders without taking up too much height
        self.tabview = ctk.CTkTabview(
            right_card, fg_color="#1E1833", 
            segmented_button_selected_color=ACCENT_PINK,
            segmented_button_selected_hover_color=ACCENT_PURPLE,
            text_color=TEXT_MAIN
        )
        self.tabview.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        
        tab_out = self.tabview.add("Output")
        tab_mesh = self.tabview.add("Mesh")
        tab_rot = self.tabview.add("Transform")

        self._build_output_tab(tab_out)
        self._build_mesh_tab(tab_mesh)
        self._build_rotation_tab(tab_rot)

        # --- Bottom Action Button ---
        self.btn = ctk.CTkButton(
            self, text="CONVERT TO GLB", height=54,
            font=ctk.CTkFont(size=18, weight="bold"),
            fg_color=ACCENT_PINK, hover_color=ACCENT_PURPLE,
            text_color=TEXT_MAIN, corner_radius=12, command=self._start
        )
        self.btn.grid(row=2, column=0, columnspan=2, padx=30, pady=(10, 30), sticky="ew")

        self._update_ui()

    # ------------------------------------------------------------------
    # Tab Builders
    # ------------------------------------------------------------------
    def _build_output_tab(self, parent) -> None:
        self.mode_var = ctk.StringVar(value="bake")
        
        ctk.CTkRadioButton(
            parent, text="Baked Texture (Standard GLB)", variable=self.mode_var, value="bake",
            command=self._update_ui, fg_color=ACCENT_CYAN, hover_color=ACCENT_CYAN, text_color=TEXT_MAIN
        ).pack(anchor="w", padx=10, pady=5)
        
        ctk.CTkRadioButton(
            parent, text="Vertex Colors (Lightweight)", variable=self.mode_var, value="vertex",
            command=self._update_ui, fg_color=ACCENT_CYAN, hover_color=ACCENT_CYAN, text_color=TEXT_MAIN
        ).pack(anchor="w", padx=10, pady=5)

        # Texture Size
        ctk.CTkLabel(parent, text="Texture Size", text_color=TEXT_MUTED).pack(anchor="w", padx=10, pady=(15, 0))
        self.tex_slider = ctk.CTkSlider(
            parent, from_=256, to=4096, number_of_steps=15,
            progress_color=ACCENT_PINK, button_color=TEXT_MAIN, button_hover_color=ACCENT_CYAN,
            command=self._on_tex_change
        )
        self.tex_slider.set(1024)
        self.tex_slider.pack(fill="x", padx=10, pady=(0, 5))
        self.tex_val = ctk.CTkLabel(parent, text="1024px", text_color=ACCENT_CYAN, font=ctk.CTkFont(weight="bold"))
        self.tex_val.pack(anchor="e", padx=10)

        # Output Path
        ctk.CTkLabel(parent, text="Output Path", text_color=TEXT_MUTED).pack(anchor="w", padx=10, pady=(15, 0))
        out_frame = ctk.CTkFrame(parent, fg_color="transparent")
        out_frame.pack(fill="x", padx=10, pady=5)
        
        self.out_entry = ctk.CTkEntry(
            out_frame, fg_color=CARD_BG, border_color=BORDER_COLOR, text_color=TEXT_MAIN
        )
        self.out_entry.pack(side="left", fill="x", expand=True)
        
        ctk.CTkButton(
            out_frame, text="...", width=40, fg_color="#2D2445", hover_color=ACCENT_PURPLE,
            command=self._browse_output
        ).pack(side="right", padx=(10, 0))

    def _build_mesh_tab(self, parent) -> None:
        # Voxel Resolution
        ctk.CTkLabel(parent, text="Voxel Resolution", text_color=TEXT_MUTED).pack(anchor="w", padx=10, pady=(10, 0))
        self.res_slider = ctk.CTkSlider(
            parent, from_=32, to=256, number_of_steps=28,
            progress_color=ACCENT_PINK, button_color=TEXT_MAIN, button_hover_color=ACCENT_CYAN,
            command=self._on_res_change
        )
        self.res_slider.set(128)
        self.res_slider.pack(fill="x", padx=10, pady=(0, 5))
        self.res_val = ctk.CTkLabel(parent, text="128³", text_color=ACCENT_CYAN, font=ctk.CTkFont(weight="bold"))
        self.res_val.pack(anchor="e", padx=10)

        # Smoothing
        ctk.CTkLabel(parent, text="Smoothing Sigma", text_color=TEXT_MUTED).pack(anchor="w", padx=10, pady=(10, 0))
        self.smooth_slider = ctk.CTkSlider(
            parent, from_=0.0, to=3.0, number_of_steps=30,
            progress_color=ACCENT_PINK, button_color=TEXT_MAIN, button_hover_color=ACCENT_CYAN,
            command=lambda v: self.smooth_val.configure(text=f"{v:.1f}")
        )
        self.smooth_slider.set(1.0)
        self.smooth_slider.pack(fill="x", padx=10, pady=(0, 5))
        self.smooth_val = ctk.CTkLabel(parent, text="1.0", text_color=ACCENT_CYAN, font=ctk.CTkFont(weight="bold"))
        self.smooth_val.pack(anchor="e", padx=10)

        # Level Fraction
        ctk.CTkLabel(parent, text="Surface Level", text_color=TEXT_MUTED).pack(anchor="w", padx=10, pady=(10, 0))
        self.level_slider = ctk.CTkSlider(
            parent, from_=0.05, to=0.5, number_of_steps=45,
            progress_color=ACCENT_PINK, button_color=TEXT_MAIN, button_hover_color=ACCENT_CYAN,
            command=lambda v: self.level_val.configure(text=f"{v:.2f}")
        )
        self.level_slider.set(0.15)
        self.level_slider.pack(fill="x", padx=10, pady=(0, 5))
        self.level_val = ctk.CTkLabel(parent, text="0.15", text_color=ACCENT_CYAN, font=ctk.CTkFont(weight="bold"))
        self.level_val.pack(anchor="e", padx=10)

    def _build_rotation_tab(self, parent) -> None:
        def make_rot_row(label, default_cmd, default_val, r):
            ctk.CTkLabel(parent, text=label, text_color=TEXT_MUTED).pack(anchor="w", padx=10, pady=(10, 0))
            slider = ctk.CTkSlider(
                parent, from_=-180, to=180, number_of_steps=360,
                progress_color=ACCENT_PINK, button_color=TEXT_MAIN, button_hover_color=ACCENT_CYAN,
                command=default_cmd
            )
            slider.set(0)
            slider.pack(fill="x", padx=10, pady=(0, 5))
            val = ctk.CTkLabel(parent, text="0°", text_color=ACCENT_CYAN, font=ctk.CTkFont(weight="bold"))
            val.pack(anchor="e", padx=10)
            return slider, val

        self.rot_x_slider, self.rot_x_val = make_rot_row(
            "Rotation X", lambda v: self.rot_x_val.configure(text=f"{int(v)}°"), 0, 0
        )
        self.rot_y_slider, self.rot_y_val = make_rot_row(
            "Rotation Y", lambda v: self.rot_y_val.configure(text=f"{int(v)}°"), 0, 1
        )
        self.rot_z_slider, self.rot_z_val = make_rot_row(
            "Rotation Z", lambda v: self.rot_z_val.configure(text=f"{int(v)}°"), 0, 2
        )

    # ------------------------------------------------------------------
    # Logic & Helpers
    # ------------------------------------------------------------------
    def _on_res_change(self, value):
        self.res_val.configure(text=f"{int(value)}³")

    def _on_tex_change(self, value):
        self.tex_val.configure(text=f"{int(value)}px")

    def _update_ui(self) -> None:
        is_bake = self.mode_var.get() == "bake"
        state = "normal" if is_bake else "disabled"
        color = ACCENT_CYAN if is_bake else TEXT_MUTED
        self.tex_slider.configure(state=state)
        self.tex_val.configure(text_color=color)

    def _browse(self) -> None:
        p = filedialog.askopenfilename(filetypes=[("PLY Files", "*.ply")])
        if p:
            self._set_input(Path(p))

    def _browse_output(self) -> None:
        initial_dir = self.input_path.parent if self.input_path else None
        initial_file = self.input_path.with_suffix(".glb").name if self.input_path else "output.glb"
        
        p = filedialog.asksaveasfilename(
            initialdir=initial_dir, initialfile=initial_file,
            filetypes=[("GLB Files", "*.glb")], defaultextension=".glb"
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
        
        self.drop_label.configure(text=f"✓ {path.name}", text_color=ACCENT_CYAN)
        self.file_info.configure(text="File loaded successfully", text_color=TEXT_MAIN)
        
        self.out_entry.delete(0, "end")
        self.out_entry.insert(0, str(self.output_path))
        self.top_status.configure(text="● Ready to Convert", text_color=ACCENT_PINK)

    def _start(self) -> None:
        if self.is_converting: return
        if not self.input_path or not self.input_path.exists():
            messagebox.showerror("Error", "Please select a valid PLY file first.")
            return

        out_str = self.out_entry.get().strip()
        if not out_str:
            messagebox.showerror("Error", "Please specify an output path.")
            return
        self.output_path = Path(out_str)

        self.is_converting = True
        self.btn.configure(state="disabled", text="PROCESSING...", fg_color="#2D2445")
        self.top_status.configure(text="● Processing...", text_color=ACCENT_PINK)

        # Gather all options from UI
        kwargs = {
            "mode": self.mode_var.get(),
            "voxel_resolution": int(self.res_slider.get()),
            "texture_size": int(self.tex_slider.get()),
            "smooth_sigma": float(self.smooth_slider.get()),
            "level_fraction": float(self.level_slider.get()),
            "rotation_x": float(self.rot_x_slider.get()),
            "rotation_y": float(self.rot_y_slider.get()),
            "rotation_z": float(self.rot_z_slider.get()),
        }

        def worker() -> None:
            try:
                convert(self.input_path, self.output_path, **kwargs)
                self.after(0, self._on_success, self.output_path)
            except Exception as e:
                self.after(0, self._on_error, str(e))

        threading.Thread(target=worker, daemon=True).start()

    def _on_success(self, out_path: Path) -> None:
        self.is_converting = False
        self.btn.configure(state="normal", text="CONVERT TO GLB", fg_color=ACCENT_PINK)
        self.top_status.configure(text="● Conversion Complete", text_color=ACCENT_CYAN)
        messagebox.showinfo("Success", f"Conversion complete!\n\nSaved to:\n{out_path}")

    def _on_error(self, msg: str) -> None:
        self.is_converting = False
        self.btn.configure(state="normal", text="CONVERT TO GLB", fg_color=ACCENT_PINK)
        self.top_status.configure(text="● Error Occurred", text_color="#FF3B30")
        messagebox.showerror("Conversion Failed", msg)


def main() -> None:
    app = App()
    app.mainloop()

if __name__ == "__main__":
    main()