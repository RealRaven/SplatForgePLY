"""Lightweight Tk canvas preview for generated triangle meshes."""

from __future__ import annotations

import math
import tkinter as tk

import numpy as np


class PreviewCanvas(tk.Canvas):
    """A small dependency-free mesh preview, not a production renderer."""

    def __init__(self, master):
        super().__init__(master, bg="#121020", highlightthickness=0, borderwidth=0)
        self.bind("<Configure>", self._on_resize)
        self.mesh_data = None
        self.rot_angle = math.radians(45)

    def clear(self) -> None:
        """Clear the preview when a different source file is selected."""
        self.mesh_data = None
        self.delete("all")
        self.create_text(
            20, 20, text="Mesh preview will appear here", anchor="nw",
            fill="#77738A", font=("TkDefaultFont", 11),
        )

    def set_mesh(self, vertices, faces, colors) -> None:
        """Store mesh arrays and cap preview work for Tk responsiveness."""
        vertices = np.asarray(vertices)
        faces = np.asarray(faces)
        if len(vertices) == 0 or len(faces) == 0:
            self.clear()
            return
        if len(faces) > 30000:
            step = int(math.ceil(len(faces) / 30000))
            faces = faces[::step]
        if colors is not None:
            colors = np.asarray(colors, dtype=np.float32)
            if colors.size and float(np.nanmax(colors)) <= 1.0:
                colors = colors * 255.0
            colors = np.clip(
                np.nan_to_num(colors, nan=0.0, posinf=255.0, neginf=0.0),
                0.0, 255.0,
            )
        self.mesh_data = (vertices, faces, colors)
        self.redraw()

    def _on_resize(self, _event) -> None:
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        if self.mesh_data is None:
            self.create_text(
                20, 20, text="Mesh preview will appear here", anchor="nw",
                fill="#77738A", font=("TkDefaultFont", 11),
            )
            return

        vertices, faces, colors = self.mesh_data
        width, height = self.winfo_width(), self.winfo_height()
        if width < 10 or height < 10:
            return

        center = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
        extent = float(np.max(vertices.max(axis=0) - vertices.min(axis=0)))
        if not math.isfinite(extent) or extent <= 1e-12:
            return
        scale = min(width, height) * 0.78 / extent

        points = vertices - center
        cosine, sine = math.cos(self.rot_angle), math.sin(self.rot_angle)
        rotated_x = points[:, 0] * cosine - points[:, 1] * sine
        rotated_y = points[:, 0] * sine + points[:, 1] * cosine
        depth = rotated_y * 0.5 - points[:, 2]
        projected = np.column_stack((
            rotated_x * scale + width * 0.5,
            -depth * scale + height * 0.5,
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
                rgb = np.array([0, 220, 240], dtype=int)
            color = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
            a, b, c = projected[triangle]
            self.create_polygon(
                a[0], a[1], b[0], b[1], c[0], c[1],
                outline=color, fill=color, width=1,
            )

    def rotate_90(self) -> None:
        self.rot_angle += math.radians(90)
        self.redraw()
