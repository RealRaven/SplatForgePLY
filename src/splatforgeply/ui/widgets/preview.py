"""Lightweight dark viewport for previewing generated triangle meshes."""

from __future__ import annotations

import math
import tkinter as tk

import numpy as np

from splatforgeply.ui import theme


class PreviewCanvas(tk.Canvas):
    """A small NumPy-backed mesh preview; it is not a production renderer."""

    MAX_PREVIEW_FACES = 14000

    def __init__(self, master):
        super().__init__(
            master,
            bg=theme.VIEWPORT_BG,
            highlightthickness=0,
            borderwidth=0,
        )
        self.bind("<Configure>", self._on_resize)
        self.mesh_data = None
        self.rot_angle = math.radians(38)
        self.scan_y = 0.0
        self._scan_job: str | None = None
        self._start_idle_animation()

    def clear(self) -> None:
        """Clear the preview and return to the animated idle viewport."""
        self.mesh_data = None
        self.scan_y = 0.0
        self._start_idle_animation()
        self.redraw()

    def set_mesh(self, vertices, faces, colors) -> None:
        """Store mesh arrays and cap preview work to keep the UI responsive."""
        vertices = np.asarray(vertices)
        faces = np.asarray(faces)
        if len(vertices) == 0 or len(faces) == 0:
            self.clear()
            return
        if len(faces) > self.MAX_PREVIEW_FACES:
            step = int(math.ceil(len(faces) / self.MAX_PREVIEW_FACES))
            faces = faces[::step]
        if colors is not None:
            colors = np.asarray(colors, dtype=np.float32)
            if colors.size and float(np.nanmax(colors)) <= 1.0:
                colors = colors * 255.0
            colors = np.clip(
                np.nan_to_num(colors, nan=0.0, posinf=255.0, neginf=0.0),
                0.0,
                255.0,
            )
        self.mesh_data = (vertices, faces, colors)
        self._stop_idle_animation()
        self.redraw()

    def _on_resize(self, _event) -> None:
        self.redraw()

    def _start_idle_animation(self) -> None:
        if self._scan_job is None:
            self._scan_job = self.after(150, self._animate_idle)

    def _stop_idle_animation(self) -> None:
        if self._scan_job is not None:
            try:
                self.after_cancel(self._scan_job)
            except tk.TclError:
                pass
            self._scan_job = None

    def _animate_idle(self) -> None:
        self._scan_job = None
        if self.mesh_data is not None:
            return
        height = max(self.winfo_height(), 1)
        self.scan_y = (self.scan_y + 3.0) % height
        self.redraw()
        if self.winfo_exists() and self.mesh_data is None:
            self._scan_job = self.after(150, self._animate_idle)

    def _draw_grid(self, width: int, height: int) -> None:
        """Draw a low-contrast perspective grid behind the model."""
        horizon = int(height * 0.55)
        center_x = width * 0.5
        self.create_line(0, horizon, width, horizon, fill=theme.GRID_COLOR, width=1)
        for index in range(-8, 9):
            bottom_x = center_x + index * width * 0.085
            self.create_line(
                center_x,
                horizon,
                bottom_x,
                height,
                fill=theme.GRID_COLOR,
                width=1,
            )
        for index in range(1, 8):
            fraction = (index / 7.0) ** 1.8
            y = horizon + fraction * (height - horizon)
            color = theme.GRID_ACCENT if index == 5 else theme.GRID_COLOR
            self.create_line(0, y, width, y, fill=color, width=1)

        center_y = height * 0.46
        self.create_line(
            center_x - 10, center_y, center_x + 10, center_y,
            fill=theme.ACCENT_RED_DARK, width=1,
        )
        self.create_line(
            center_x, center_y - 10, center_x, center_y + 10,
            fill=theme.ACCENT_RED_DARK, width=1,
        )

    def redraw(self) -> None:
        self.delete("all")
        width, height = self.winfo_width(), self.winfo_height()
        if width < 10 or height < 10:
            return
        self._draw_grid(width, height)

        if self.mesh_data is None:
            scan = self.scan_y % max(height, 1)
            self.create_line(
                0, scan, width, scan,
                fill=theme.GRID_ACCENT,
                width=2,
            )
            self.create_text(
                width * 0.5,
                height * 0.40,
                text="VIEWPORT STANDBY",
                fill=theme.TEXT_MAIN,
                font=(theme.FONT_FAMILY, 14, "bold"),
            )
            self.create_text(
                width * 0.5,
                height * 0.40 + 27,
                text="LOAD A GAUSSIAN-SPLAT PLY TO BUILD THE SCENE",
                fill=theme.TEXT_MUTED,
                font=(theme.FONT_FAMILY, 8, "bold"),
            )
            return

        vertices, faces, colors = self.mesh_data
        center = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
        extent = float(np.max(vertices.max(axis=0) - vertices.min(axis=0)))
        if not math.isfinite(extent) or extent <= 1e-12:
            return
        scale = min(width, height) * 0.72 / extent

        points = vertices - center
        cosine, sine = math.cos(self.rot_angle), math.sin(self.rot_angle)
        rotated_x = points[:, 0] * cosine - points[:, 1] * sine
        rotated_y = points[:, 0] * sine + points[:, 1] * cosine
        depth = rotated_y * 0.5 - points[:, 2]
        projected = np.column_stack((
            rotated_x * scale + width * 0.5,
            -depth * scale + height * 0.49,
        ))

        p0, p1, p2 = (
            projected[faces[:, 0]],
            projected[faces[:, 1]],
            projected[faces[:, 2]],
        )
        cross = (
            (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
            - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
        )
        facing = np.abs(cross) / np.maximum(np.abs(cross), 1e-8)
        lighting = np.clip(np.abs(-0.8 * facing + 0.2), 0.3, 1.0)
        face_depth = depth[faces].mean(axis=1)

        for face_index in np.argsort(face_depth)[::-1]:
            triangle = faces[face_index]
            if colors is not None and len(colors) > int(triangle.max()):
                base = colors[triangle].mean(axis=0)
                rgb = np.clip(base[:3] * lighting[face_index], 0, 255).astype(int)
            else:
                rgb = np.array([210, 74, 62], dtype=int)
            color = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
            a, b, c = projected[triangle]
            self.create_polygon(
                a[0], a[1], b[0], b[1], c[0], c[1],
                outline=color,
                fill=color,
                width=1,
            )

        self.create_text(
            14,
            14,
            text=f"MESH PREVIEW  ·  {len(vertices):,} VERTICES  ·  {len(faces):,} FACES",
            anchor="nw",
            fill=theme.TEXT_MUTED,
            font=(theme.FONT_FAMILY, 8, "bold"),
        )

    def rotate_90(self) -> None:
        """Rotate the current preview by ninety degrees."""
        self.rot_angle += math.radians(90)
        self.redraw()

    def close(self) -> None:
        """Stop scheduled preview animation before the window is destroyed."""
        self._stop_idle_animation()
