"""Settings panel with tabs."""

import customtkinter as ctk

from splatforgeply.core.device import get_device_status
from splatforgeply.ui import theme


class SettingsPanel(ctk.CTkFrame):
    def __init__(self, master):
        super().__init__(
            master,
            fg_color=theme.CARD_BG,
            corner_radius=16,
            border_width=1,
            border_color=theme.BORDER_COLOR,
        )

        ctk.CTkLabel(
            self,
            text="2. Parameters",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=theme.TEXT_MUTED,
        ).pack(anchor="w", padx=20, pady=(20, 5))

        self.tabview = ctk.CTkTabview(
            self,
            fg_color="#1E1833",
            segmented_button_selected_color=theme.ACCENT_PINK,
            segmented_button_selected_hover_color=theme.ACCENT_PURPLE,
            text_color=theme.TEXT_MAIN,
        )
        self.tabview.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        tab_out = self.tabview.add("Output")
        tab_mesh = self.tabview.add("Mesh")
        tab_colors = self.tabview.add("Colors")
        tab_rot = self.tabview.add("Transform")

        self._build_output_tab(tab_out)
        self._build_mesh_tab(tab_mesh)
        self._build_color_tab(tab_colors)
        self._build_rotation_tab(tab_rot)

    def _build_output_tab(self, parent):
        self.mode_var = ctk.StringVar(value="bake")
        ctk.CTkRadioButton(
            parent,
            text="Baked Texture (Standard GLB)",
            variable=self.mode_var,
            value="bake",
            fg_color=theme.ACCENT_CYAN,
            hover_color=theme.ACCENT_CYAN,
            text_color=theme.TEXT_MAIN,
        ).pack(anchor="w", padx=10, pady=5)
        ctk.CTkRadioButton(
            parent,
            text="Vertex Colors (Lightweight)",
            variable=self.mode_var,
            value="vertex",
            fg_color=theme.ACCENT_CYAN,
            hover_color=theme.ACCENT_CYAN,
            text_color=theme.TEXT_MAIN,
        ).pack(anchor="w", padx=10, pady=5)

        ctk.CTkLabel(
            parent, text="Compute Device", text_color=theme.TEXT_MUTED
        ).pack(anchor="w", padx=10, pady=(15, 0))
        self.device_var = ctk.StringVar(value="Auto")
        ctk.CTkOptionMenu(
            parent,
            values=["Auto", "CPU", "GPU"],
            variable=self.device_var,
            fg_color=theme.ACCENT_PURPLE,
            button_color=theme.ACCENT_PINK,
            button_hover_color="#cc0066",
            text_color=theme.TEXT_MAIN,
        ).pack(fill="x", padx=10, pady=(5, 4))
        self.device_status = ctk.CTkLabel(
            parent,
            text=get_device_status(),
            text_color=theme.TEXT_MUTED,
            wraplength=300,
            justify="left",
        )
        self.device_status.pack(anchor="w", padx=10, pady=(0, 8))

        ctk.CTkLabel(
            parent, text="Texture Size", text_color=theme.TEXT_MUTED
        ).pack(anchor="w", padx=10, pady=(15, 0))
        self.tex_slider = ctk.CTkSlider(
            parent,
            from_=256,
            to=4096,
            number_of_steps=15,
            progress_color=theme.ACCENT_PINK,
            button_color=theme.TEXT_MAIN,
            command=lambda value: self.tex_val.configure(text=f"{int(value)}px"),
        )
        # Dense reconstructions can produce tens of thousands of UV charts.
        # 4096px gives the packer enough atlas area without reducing chart padding.
        self.tex_slider.set(4096)
        self.tex_slider.pack(fill="x", padx=10, pady=(0, 5))
        self.tex_val = ctk.CTkLabel(
            parent,
            text="4096px",
            text_color=theme.ACCENT_CYAN,
            font=ctk.CTkFont(weight="bold"),
        )
        self.tex_val.pack(anchor="e", padx=10)

        self.lighting_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            parent,
            text="Bake simple lighting into colors (darkens!)",
            variable=self.lighting_var,
            fg_color=theme.ACCENT_CYAN,
            text_color=theme.TEXT_MAIN,
        ).pack(anchor="w", padx=10, pady=(15, 5))

        self.save_steps_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            parent,
            text="Save intermediate pipeline steps",
            variable=self.save_steps_var,
            fg_color=theme.ACCENT_CYAN,
            text_color=theme.TEXT_MAIN,
        ).pack(anchor="w", padx=10, pady=(10, 5))
        ctk.CTkLabel(
            parent,
            text="Creates a *_steps folder next to the input PLY.",
            text_color=theme.TEXT_MUTED,
            wraplength=300,
            justify="left",
        ).pack(anchor="w", padx=10, pady=(0, 5))

    def _build_mesh_tab(self, parent):
        ctk.CTkLabel(
            parent, text="Voxel Resolution", text_color=theme.TEXT_MUTED
        ).pack(anchor="w", padx=10, pady=(10, 0))

        # Six evenly spaced steps retain the common lower-resolution presets.
        self.res_slider = ctk.CTkSlider(
            parent,
            from_=64,
            to=576,
            number_of_steps=9,
            progress_color=theme.ACCENT_PINK,
            button_color=theme.TEXT_MAIN,
            command=lambda value: self.res_val.configure(text=f"{int(value)}³"),
        )
        self.res_slider.set(576)
        self.res_slider.pack(fill="x", padx=10, pady=(0, 5))
        self.res_val = ctk.CTkLabel(
            parent,
            text="576³",
            text_color=theme.ACCENT_CYAN,
            font=ctk.CTkFont(weight="bold"),
        )
        self.res_val.pack(anchor="e", padx=10)

        ctk.CTkLabel(
            parent,
            text="Minor Gaussian volume smoothing",
            text_color=theme.TEXT_MUTED,
        ).pack(anchor="w", padx=10, pady=(10, 0))
        self.smooth_slider = ctk.CTkSlider(
            parent,
            from_=0.0,
            to=3.0,
            number_of_steps=30,
            progress_color=theme.ACCENT_PINK,
            button_color=theme.TEXT_MAIN,
            command=lambda value: self.smooth_val.configure(text=f"{value:.1f}"),
        )
        self.smooth_slider.set(0.0)
        self.smooth_slider.pack(fill="x", padx=10, pady=(0, 5))
        self.smooth_val = ctk.CTkLabel(
            parent,
            text="0.0",
            text_color=theme.ACCENT_CYAN,
            font=ctk.CTkFont(weight="bold"),
        )
        self.smooth_val.pack(anchor="e", padx=10)

        ctk.CTkLabel(
            parent,
            text="Surface opacity threshold",
            text_color=theme.TEXT_MUTED,
        ).pack(anchor="w", padx=10, pady=(10, 0))
        self.level_slider = ctk.CTkSlider(
            parent,
            from_=0.01,
            to=0.5,
            number_of_steps=49,
            progress_color=theme.ACCENT_PINK,
            button_color=theme.TEXT_MAIN,
            command=lambda value: self.level_val.configure(text=f"{value:.2f}"),
        )
        self.level_slider.set(0.05)
        self.level_slider.pack(fill="x", padx=10, pady=(0, 5))
        self.level_val = ctk.CTkLabel(
            parent,
            text="0.05",
            text_color=theme.ACCENT_CYAN,
            font=ctk.CTkFont(weight="bold"),
        )
        self.level_val.pack(anchor="e", padx=10)

        ctk.CTkLabel(
            parent,
            text="Shape-preserving mesh smoothing",
            text_color=theme.TEXT_MUTED,
        ).pack(anchor="w", padx=10, pady=(10, 0))
        self.mesh_smooth_slider = ctk.CTkSlider(
            parent,
            from_=0,
            to=10,
            number_of_steps=10,
            progress_color=theme.ACCENT_PINK,
            button_color=theme.TEXT_MAIN,
            command=lambda value: self.mesh_smooth_val.configure(text=f"{int(value)}"),
        )
        self.mesh_smooth_slider.set(1)
        self.mesh_smooth_slider.pack(fill="x", padx=10, pady=(0, 5))
        self.mesh_smooth_val = ctk.CTkLabel(
            parent,
            text="1",
            text_color=theme.ACCENT_CYAN,
            font=ctk.CTkFont(weight="bold"),
        )
        self.mesh_smooth_val.pack(anchor="e", padx=10)

    def _build_color_tab(self, parent):
        """Build controls for surface color smoothing."""

        ctk.CTkLabel(
            parent, text="Color Smoothing Passes", text_color=theme.TEXT_MUTED
        ).pack(anchor="w", padx=10, pady=(12, 0))
        self.color_iterations_slider = ctk.CTkSlider(
            parent, from_=0, to=8, number_of_steps=8,
            progress_color=theme.ACCENT_PINK,
            button_color=theme.TEXT_MAIN,
            command=lambda value: self.color_iterations_val.configure(
                text=str(int(round(value)))
            ),
        )
        self.color_iterations_slider.set(2)
        self.color_iterations_slider.pack(fill="x", padx=10, pady=(0, 5))
        self.color_iterations_val = ctk.CTkLabel(
            parent, text="2", text_color=theme.ACCENT_CYAN,
            font=ctk.CTkFont(weight="bold"),
        )
        self.color_iterations_val.pack(anchor="e", padx=10)

        ctk.CTkLabel(
            parent, text="Smoothing Strength", text_color=theme.TEXT_MUTED
        ).pack(anchor="w", padx=10, pady=(10, 0))
        self.color_strength_slider = ctk.CTkSlider(
            parent, from_=0.0, to=1.0, number_of_steps=20,
            progress_color=theme.ACCENT_PINK,
            button_color=theme.TEXT_MAIN,
            command=lambda value: self.color_strength_val.configure(
                text=f"{value:.2f}"
            ),
        )
        self.color_strength_slider.set(0.45)
        self.color_strength_slider.pack(fill="x", padx=10, pady=(0, 5))
        self.color_strength_val = ctk.CTkLabel(
            parent, text="0.45", text_color=theme.ACCENT_CYAN,
            font=ctk.CTkFont(weight="bold"),
        )
        self.color_strength_val.pack(anchor="e", padx=10)

        ctk.CTkLabel(
            parent, text="Color Detail Preservation", text_color=theme.TEXT_MUTED
        ).pack(anchor="w", padx=10, pady=(10, 0))
        self.color_sigma_slider = ctk.CTkSlider(
            parent, from_=0.1, to=1.5, number_of_steps=28,
            progress_color=theme.ACCENT_PINK,
            button_color=theme.TEXT_MAIN,
            command=lambda value: self.color_sigma_val.configure(
                text=f"{value:.2f}"
            ),
        )
        self.color_sigma_slider.set(0.5)
        self.color_sigma_slider.pack(fill="x", padx=10, pady=(0, 5))
        self.color_sigma_val = ctk.CTkLabel(
            parent, text="0.50", text_color=theme.ACCENT_CYAN,
            font=ctk.CTkFont(weight="bold"),
        )
        self.color_sigma_val.pack(anchor="e", padx=10)

        ctk.CTkLabel(
            parent,
            text=(
                "More passes and strength reduce isolated color noise. "
                "The detail setting controls how readily different colors "
                "blend; lower values preserve sharper color boundaries."
            ),
            text_color=theme.TEXT_MUTED,
            wraplength=300,
            justify="left",
        ).pack(anchor="w", padx=10, pady=(12, 5))

    def _build_rotation_tab(self, parent):
        self.rot_sliders = {}
        for axis in ["X", "Y", "Z"]:
            ctk.CTkLabel(
                parent, text=f"Rotation {axis}", text_color=theme.TEXT_MUTED
            ).pack(anchor="w", padx=10, pady=(10, 0))
            value_label = ctk.CTkLabel(
                parent,
                text="0°",
                text_color=theme.ACCENT_CYAN,
                font=ctk.CTkFont(weight="bold"),
            )
            slider = ctk.CTkSlider(
                parent,
                from_=-180,
                to=180,
                number_of_steps=360,
                progress_color=theme.ACCENT_PINK,
                button_color=theme.TEXT_MAIN,
                command=lambda value, label=value_label: label.configure(
                    text=f"{int(value)}°"
                ),
            )
            slider.set(0)
            slider.pack(fill="x", padx=10, pady=(0, 5))
            value_label.pack(anchor="e", padx=10)
            self.rot_sliders[axis] = slider

    def get_options(self) -> dict:
        return {
            "mode": self.mode_var.get(),
            "device": self.device_var.get().strip().lower(),
            "voxel_resolution": int(self.res_slider.get()),
            "texture_size": int(self.tex_slider.get()),
            "smooth_sigma": float(self.smooth_slider.get()),
            "opacity_threshold": float(self.level_slider.get()),
            "support_sigma": 3.0,
            "mesh_smoothing": int(self.mesh_smooth_slider.get()),
            "color_smoothing_iterations": int(round(self.color_iterations_slider.get())),
            "color_smoothing_strength": float(self.color_strength_slider.get()),
            "color_smoothing_sigma": float(self.color_sigma_slider.get()),
            "save_pipeline_steps": bool(self.save_steps_var.get()),
            "rotation_x": float(self.rot_sliders["X"].get()),
            "rotation_y": float(self.rot_sliders["Y"].get()),
            "rotation_z": float(self.rot_sliders["Z"].get()),
            "bake_lighting": bool(self.lighting_var.get()),
        }
