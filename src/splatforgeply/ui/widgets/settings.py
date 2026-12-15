"""Single-page conversion control deck for SplatForgePLY."""

from __future__ import annotations

import customtkinter as ctk

from splatforgeply.core.device import get_device_status
from splatforgeply.ui import theme
from splatforgeply.ui.texture_scale import (
    TEXTURE_SIZE_LEVELS,
    format_texture_size,
    texture_size_from_level,
)


class SettingsPanel(ctk.CTkFrame):
    """Scrollable, tab-free settings panel with a compact game-dashboard style."""

    def __init__(self, master):
        super().__init__(
            master,
            fg_color=theme.CARD_BG,
            corner_radius=16,
            border_width=1,
            border_color=theme.BORDER_COLOR,
        )

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, padx=18, pady=(16, 10), sticky="ew")
        header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            header,
            text="02  /  CONTROL DECK",
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=14, weight="bold"),
            text_color=theme.TEXT_MAIN,
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            header,
            text="Tune the reconstruction and export pipeline",
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=11),
            text_color=theme.TEXT_MUTED,
        ).grid(row=1, column=0, pady=(3, 0), sticky="w")
        ctk.CTkLabel(
            header,
            text="LIVE SETTINGS",
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=9, weight="bold"),
            text_color=theme.ACCENT_RED,
        ).grid(row=0, column=1, rowspan=2, padx=(8, 0), sticky="e")

        self.scroll = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent",
            corner_radius=0,
            scrollbar_button_color=theme.BORDER_COLOR,
            scrollbar_button_hover_color=theme.ACCENT_RED,
        )
        self.scroll.grid(row=1, column=0, padx=9, pady=(0, 10), sticky="nsew")
        self.scroll.grid_columnconfigure(0, weight=1)

        self._build_output_section()
        self._build_geometry_section()
        self._build_color_section()
        self._build_texture_section()
        self._build_transform_section()
        self._build_extra_section()

    def _section(self, number: str, title: str, subtitle: str) -> ctk.CTkFrame:
        """Create a visually separated section and return its content frame."""
        card = ctk.CTkFrame(
            self.scroll,
            fg_color=theme.CARD_RAISED,
            corner_radius=12,
            border_width=1,
            border_color=theme.BORDER_SOFT,
        )
        card.pack(fill="x", padx=2, pady=(0, 10))
        card.grid_columnconfigure(0, weight=1)

        heading = ctk.CTkFrame(card, fg_color="transparent")
        heading.pack(fill="x", padx=13, pady=(11, 8))
        ctk.CTkLabel(
            heading,
            text=number,
            width=26,
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=10, weight="bold"),
            text_color=theme.ACCENT_RED,
            anchor="w",
        ).pack(side="left")
        text_frame = ctk.CTkFrame(heading, fg_color="transparent")
        text_frame.pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(
            text_frame,
            text=title,
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=12, weight="bold"),
            text_color=theme.TEXT_MAIN,
            anchor="w",
        ).pack(anchor="w")
        ctk.CTkLabel(
            text_frame,
            text=subtitle,
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=10),
            text_color=theme.TEXT_MUTED,
            anchor="w",
        ).pack(anchor="w", pady=(1, 0))

        content = ctk.CTkFrame(card, fg_color="transparent")
        content.pack(fill="x", padx=13, pady=(0, 12))
        content.grid_columnconfigure(0, weight=1)
        return content

    def _add_slider(
        self,
        parent,
        *,
        title: str,
        attribute: str,
        minimum: float,
        maximum: float,
        steps: int,
        initial: float,
        formatter,
        pady: tuple[int, int] = (7, 0),
    ) -> ctk.CTkSlider:
        """Add a labelled slider with its current value aligned to the right."""
        block = ctk.CTkFrame(parent, fg_color="transparent")
        block.pack(fill="x", pady=pady)
        line = ctk.CTkFrame(block, fg_color="transparent")
        line.pack(fill="x")
        line.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            line,
            text=title,
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=11),
            text_color=theme.TEXT_MUTED,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")
        value_label = ctk.CTkLabel(
            line,
            text=formatter(initial),
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=11, weight="bold"),
            text_color=theme.TEXT_MAIN,
            anchor="e",
        )
        value_label.grid(row=0, column=1, sticky="e")

        slider = ctk.CTkSlider(
            block,
            from_=minimum,
            to=maximum,
            number_of_steps=steps,
            height=16,
            fg_color=theme.SURFACE_INSET,
            progress_color=theme.ACCENT_RED,
            button_color=theme.TEXT_MAIN,
            button_hover_color=theme.ACCENT_RED_HOVER,
            command=lambda value, label=value_label, fmt=formatter: label.configure(
                text=fmt(value)
            ),
        )
        slider.set(initial)
        slider.pack(fill="x", pady=(2, 0))
        setattr(self, attribute, slider)
        return slider

    def _build_output_section(self) -> None:
        parent = self._section(
            "01", "OUTPUT & DEVICE", "Choose the GLB material and compute backend"
        )

        ctk.CTkLabel(
            parent,
            text="EXPORT MODE",
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=9, weight="bold"),
            text_color=theme.TEXT_DIM,
        ).pack(anchor="w")
        self.mode_choice_var = ctk.StringVar(value="BAKED TEXTURE")
        self.mode_var = ctk.StringVar(value="bake")
        self.mode_segment = ctk.CTkSegmentedButton(
            parent,
            values=["BAKED TEXTURE", "VERTEX COLORS"],
            variable=self.mode_choice_var,
            command=self._on_mode_changed,
            height=34,
            corner_radius=8,
            fg_color=theme.SURFACE_INSET,
            selected_color=theme.ACCENT_RED,
            selected_hover_color=theme.ACCENT_RED_HOVER,
            unselected_color=theme.SURFACE_INSET,
            unselected_hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT_MUTED,
            text_color_disabled=theme.TEXT_DIM,
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=10, weight="bold"),
        )
        self.mode_segment.pack(fill="x", pady=(5, 12))

        ctk.CTkLabel(
            parent,
            text="COMPUTE DEVICE",
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=9, weight="bold"),
            text_color=theme.TEXT_DIM,
        ).pack(anchor="w")
        self.device_var = ctk.StringVar(value="Auto")
        self.device_segment = ctk.CTkSegmentedButton(
            parent,
            values=["Auto", "CPU", "GPU"],
            variable=self.device_var,
            height=32,
            corner_radius=8,
            fg_color=theme.SURFACE_INSET,
            selected_color=theme.ACCENT_RED,
            selected_hover_color=theme.ACCENT_RED_HOVER,
            unselected_color=theme.SURFACE_INSET,
            unselected_hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT_MUTED,
            text_color_disabled=theme.TEXT_DIM,
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=10, weight="bold"),
        )
        self.device_segment.pack(fill="x", pady=(5, 5))
        self.device_status = ctk.CTkLabel(
            parent,
            text=get_device_status(),
            text_color=theme.TEXT_MUTED,
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=9),
            justify="left",
            anchor="w",
            wraplength=340,
        )
        self.device_status.pack(fill="x", pady=(0, 12))

        texture_heading = ctk.CTkFrame(parent, fg_color="transparent")
        texture_heading.pack(fill="x")
        ctk.CTkLabel(
            texture_heading,
            text="TEXTURE RESOLUTION",
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=9, weight="bold"),
            text_color=theme.TEXT_DIM,
        ).pack(side="left")
        self.tex_val = ctk.CTkLabel(
            texture_heading,
            text=format_texture_size(4096),
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=10, weight="bold"),
            text_color=theme.TEXT_MAIN,
        )
        self.tex_val.pack(side="right")

        texture_controls = ctk.CTkFrame(parent, fg_color="transparent")
        texture_controls.pack(fill="x", pady=(3, 0))
        texture_controls.grid_columnconfigure(1, weight=1)
        self.tex_down_button = ctk.CTkButton(
            texture_controls,
            text="−",
            width=30,
            height=28,
            corner_radius=7,
            fg_color=theme.SURFACE_INSET,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT_MAIN,
            font=ctk.CTkFont(size=16, weight="bold"),
            command=lambda: self._step_texture(-1),
        )
        self.tex_down_button.grid(row=0, column=0, padx=(0, 8))
        self.tex_slider = ctk.CTkSlider(
            texture_controls,
            from_=0,
            to=TEXTURE_SIZE_LEVELS,
            number_of_steps=TEXTURE_SIZE_LEVELS,
            height=16,
            fg_color=theme.SURFACE_INSET,
            progress_color=theme.ACCENT_RED,
            button_color=theme.TEXT_MAIN,
            button_hover_color=theme.ACCENT_RED_HOVER,
            command=self._on_texture_level_changed,
        )
        self.tex_slider.set(5)  # 128px doubled five times = 4096px.
        self.tex_slider.grid(row=0, column=1, sticky="ew")
        self.tex_up_button = ctk.CTkButton(
            texture_controls,
            text="+",
            width=30,
            height=28,
            corner_radius=7,
            fg_color=theme.SURFACE_INSET,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT_MAIN,
            font=ctk.CTkFont(size=16, weight="bold"),
            command=lambda: self._step_texture(1),
        )
        self.tex_up_button.grid(row=0, column=2, padx=(8, 0))

        ticks = ctk.CTkFrame(parent, fg_color="transparent")
        ticks.pack(fill="x", pady=(1, 0))
        for column, label in enumerate(("128", "512", "2K", "8K", "32K")):
            ticks.grid_columnconfigure(column, weight=1)
            ctk.CTkLabel(
                ticks,
                text=label,
                font=ctk.CTkFont(family=theme.FONT_FAMILY, size=8),
                text_color=theme.TEXT_DIM,
                anchor=("w" if column == 0 else "e" if column == 4 else "center"),
            ).grid(row=0, column=column, sticky="ew")

        self.texture_warning = ctk.CTkLabel(
            parent,
            text="",
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=9),
            text_color=theme.ACCENT_AMBER,
            justify="left",
            anchor="w",
            wraplength=340,
        )
        self.texture_warning.pack(fill="x", pady=(5, 0))
        self._on_texture_level_changed(5)
        self._on_mode_changed(self.mode_choice_var.get())

    def _on_mode_changed(self, value: str) -> None:
        """Update mode state without disabling the texture finishing sliders."""
        baked = value == "BAKED TEXTURE"
        self.mode_var.set("bake" if baked else "vertex")
        state = "normal" if baked else "disabled"

        # Texture resolution controls only apply to baked-texture exports.
        for control in (self.tex_slider, self.tex_down_button, self.tex_up_button):
            control.configure(state=state)

        # Keep blur and edge-smear sliders movable in both modes. Their settings
        # are retained in either mode and are applied when baking a texture.
        for attribute in ("texture_blur_slider", "texture_smear_slider"):
            control = getattr(self, attribute, None)
            if control is not None:
                control.configure(state="normal")

        self.tex_val.configure(
            text_color=theme.TEXT_MAIN if baked else theme.TEXT_DIM
        )
        self.texture_warning.configure(
            text=(
                "High-memory export: 16K–32K textures can require substantial RAM."
                if baked and texture_size_from_level(self.tex_slider.get()) >= 16384
                else ""
            )
        )

    def _step_texture(self, direction: int) -> None:
        level = int(round(self.tex_slider.get())) + int(direction)
        level = max(0, min(TEXTURE_SIZE_LEVELS, level))
        self.tex_slider.set(level)
        self._on_texture_level_changed(level)

    def _on_texture_level_changed(self, level: float) -> None:
        size = texture_size_from_level(level)
        self.tex_val.configure(text=format_texture_size(size))
        if hasattr(self, "texture_warning"):
            baked = self.mode_choice_var.get() == "BAKED TEXTURE"
            self.texture_warning.configure(
                text=(
                    "High-memory export: 16K–32K textures can require substantial RAM."
                    if baked and size >= 16384
                    else ""
                )
            )

    def _build_geometry_section(self) -> None:
        parent = self._section(
            "02", "GEOMETRY", "Control volume detail and reconstructed surface shape"
        )
        self._add_slider(
            parent,
            title="Voxel resolution",
            attribute="res_slider",
            minimum=64,
            maximum=576,
            steps=32,
            initial=576,
            formatter=lambda value: f"{int(round(value))}³",
        )
        self._add_slider(
            parent,
            title="Minor Gaussian volume smoothing",
            attribute="smooth_slider",
            minimum=0.0,
            maximum=3.0,
            steps=30,
            initial=0.0,
            formatter=lambda value: f"{value:.1f}",
        )
        self._add_slider(
            parent,
            title="Surface opacity threshold",
            attribute="level_slider",
            minimum=0.01,
            maximum=0.5,
            steps=49,
            initial=0.05,
            formatter=lambda value: f"{value:.2f}",
        )
        self._add_slider(
            parent,
            title="Shape-preserving mesh smoothing",
            attribute="mesh_smooth_slider",
            minimum=0,
            maximum=100,
            steps=10,
            initial=1,
            formatter=lambda value: str(int(round(value))),
        )

    def _build_color_section(self) -> None:
        parent = self._section(
            "03", "SURFACE COLOR", "Reduce isolated color noise while retaining detail"
        )
        self._add_slider(
            parent,
            title="Color smoothing passes",
            attribute="color_iterations_slider",
            minimum=0,
            maximum=8,
            steps=8,
            initial=2,
            formatter=lambda value: str(int(round(value))),
        )
        self._add_slider(
            parent,
            title="Smoothing strength",
            attribute="color_strength_slider",
            minimum=0.0,
            maximum=1.0,
            steps=20,
            initial=0.45,
            formatter=lambda value: f"{value:.2f}",
        )
        self._add_slider(
            parent,
            title="Color detail preservation",
            attribute="color_sigma_slider",
            minimum=0.1,
            maximum=1.5,
            steps=28,
            initial=0.5,
            formatter=lambda value: f"{value:.2f}",
        )

    def _build_texture_section(self) -> None:
        parent = self._section(
            "04",
            "TEXTURE FINISHING",
            "Adjustable in either mode; applied to baked textures only",
        )
        self._add_slider(
            parent,
            title="Texture blur passes",
            attribute="texture_blur_slider",
            minimum=0,
            maximum=5,
            steps=5,
            initial=0,
            formatter=lambda value: str(int(round(value))),
        )
        ctk.CTkLabel(
            parent,
            text=(
                "Softens baked texture noise. Only pixels from the same UV island "
                "are blended."
            ),
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=9),
            text_color=theme.TEXT_MUTED,
            wraplength=340,
            justify="left",
        ).pack(anchor="w", pady=(2, 5))
        self._add_slider(
            parent,
            title="Extra edge-smear padding",
            attribute="texture_smear_slider",
            minimum=0,
            maximum=8,
            steps=8,
            initial=0,
            formatter=lambda value: f"{int(round(value))} px",
        )
        ctk.CTkLabel(
            parent,
            text=(
                "Extends each island's edge colors farther into its own UV padding "
                "to help hide seams."
            ),
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=9),
            text_color=theme.TEXT_MUTED,
            wraplength=340,
            justify="left",
        ).pack(anchor="w", pady=(2, 0))

    def _build_transform_section(self) -> None:
        parent = self._section(
            "05", "TRANSFORM", "Adjust model orientation before reconstruction"
        )
        self.rot_sliders: dict[str, ctk.CTkSlider] = {}
        for axis in ("X", "Y", "Z"):
            line = ctk.CTkFrame(parent, fg_color="transparent")
            line.pack(fill="x", pady=(4, 2))
            line.grid_columnconfigure(1, weight=1)
            ctk.CTkLabel(
                line,
                text=axis,
                width=18,
                font=ctk.CTkFont(family=theme.FONT_FAMILY, size=10, weight="bold"),
                text_color=theme.TEXT_MAIN,
                anchor="w",
            ).grid(row=0, column=0, padx=(0, 8), sticky="w")
            value_label = ctk.CTkLabel(
                line,
                text="0°",
                width=38,
                font=ctk.CTkFont(family=theme.FONT_FAMILY, size=10, weight="bold"),
                text_color=theme.TEXT_MUTED,
                anchor="e",
            )
            value_label.grid(row=0, column=2, padx=(8, 0), sticky="e")
            slider = ctk.CTkSlider(
                line,
                from_=-180,
                to=180,
                number_of_steps=360,
                height=14,
                fg_color=theme.SURFACE_INSET,
                progress_color=theme.ACCENT_RED,
                button_color=theme.TEXT_MAIN,
                button_hover_color=theme.ACCENT_RED_HOVER,
                command=lambda value, label=value_label: label.configure(
                    text=f"{int(round(value))}°"
                ),
            )
            slider.set(0)
            slider.grid(row=0, column=1, sticky="ew")
            self.rot_sliders[axis] = slider

    def _build_extra_section(self) -> None:
        parent = self._section(
            "06", "PIPELINE OPTIONS", "Optional diagnostics and export shading"
        )
        self.lighting_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            parent,
            text="Bake simple lighting into surface colors",
            variable=self.lighting_var,
            fg_color=theme.ACCENT_RED,
            hover_color=theme.ACCENT_RED_HOVER,
            border_color=theme.BORDER_COLOR,
            text_color=theme.TEXT_MAIN,
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=10),
        ).pack(anchor="w", pady=(1, 8))

        self.save_steps_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            parent,
            text="Save intermediate pipeline steps",
            variable=self.save_steps_var,
            fg_color=theme.ACCENT_RED,
            hover_color=theme.ACCENT_RED_HOVER,
            border_color=theme.BORDER_COLOR,
            text_color=theme.TEXT_MAIN,
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=10),
        ).pack(anchor="w")
        ctk.CTkLabel(
            parent,
            text="Writes a *_steps folder beside the source PLY for debugging.",
            font=ctk.CTkFont(family=theme.FONT_FAMILY, size=9),
            text_color=theme.TEXT_MUTED,
            wraplength=340,
            justify="left",
        ).pack(anchor="w", padx=(25, 0), pady=(3, 0))

    def get_options(self) -> dict:
        """Return values using the names accepted by ``convert``."""
        return {
            "mode": self.mode_var.get(),
            "device": self.device_var.get().strip().lower(),
            "voxel_resolution": int(round(self.res_slider.get())),
            "texture_size": texture_size_from_level(self.tex_slider.get()),
            "texture_blur_iterations": int(round(self.texture_blur_slider.get())),
            "texture_smear_padding": int(round(self.texture_smear_slider.get())),
            "smooth_sigma": float(self.smooth_slider.get()),
            "opacity_threshold": float(self.level_slider.get()),
            "support_sigma": 3.0,
            "mesh_smoothing": int(round(self.mesh_smooth_slider.get())),
            "color_smoothing_iterations": int(round(self.color_iterations_slider.get())),
            "color_smoothing_strength": float(self.color_strength_slider.get()),
            "color_smoothing_sigma": float(self.color_sigma_slider.get()),
            "save_pipeline_steps": bool(self.save_steps_var.get()),
            "rotation_x": float(self.rot_sliders["X"].get()),
            "rotation_y": float(self.rot_sliders["Y"].get()),
            "rotation_z": float(self.rot_sliders["Z"].get()),
            "bake_lighting": bool(self.lighting_var.get()),
        }
