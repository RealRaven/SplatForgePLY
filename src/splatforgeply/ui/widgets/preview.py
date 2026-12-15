
"""Lightweight triangle-mesh viewport for SplatForgePLY."""
from __future__ import annotations

import math
import tkinter as tk

import numpy as np

from splatforgeply.ui import theme


class PreviewCanvas(tk.Canvas):
    """NumPy-backed triangle mesh renderer with a simple 3D camera."""

    def __init__(self, master):
        super().__init__(
            master,
            bg=theme.VIEWPORT_BG,
            highlightthickness=0,
            borderwidth=0,
        )

        self.bind("<Configure>", self._on_resize)

        self.mesh_data = None

        # Camera rotation.
        self.rot_angle = math.radians(38)
        self.pitch_angle = math.radians(-18)

        self.scan_y = 0.0
        self._scan_job: str | None = None

        self._start_idle_animation()

    def clear(self) -> None:
        self.mesh_data = None
        self.scan_y = 0.0
        self._start_idle_animation()
        self.redraw()

    def set_mesh(self, vertices, faces, colors) -> None:
        """Store the complete generated triangle mesh."""

        vertices = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int64)

        if (
            vertices.ndim != 2
            or vertices.shape[1] < 3
            or faces.ndim != 2
            or faces.shape[1] < 3
            or len(vertices) == 0
            or len(faces) == 0
        ):
            self.clear()
            return

        vertices = vertices[:, :3]
        faces = faces[:, :3]

        # Remove invalid face indices.
        valid = np.all(
            (faces >= 0) & (faces < len(vertices)),
            axis=1,
        )
        faces = faces[valid]

        if len(faces) == 0:
            self.clear()
            return

        if not np.all(np.isfinite(vertices)):
            self.clear()
            return

        if colors is not None:
            colors = np.asarray(colors, dtype=np.float64)

            if colors.ndim != 2 or len(colors) != len(vertices):
                colors = None
            else:
                colors = colors[:, :3]

                if colors.size:
                    finite = colors[np.isfinite(colors)]

                    if finite.size and finite.max() <= 1.0:
                        colors *= 255.0

                    colors = np.clip(
                        np.nan_to_num(
                            colors,
                            nan=0.0,
                            posinf=255.0,
                            neginf=0.0,
                        ),
                        0,
                        255,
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
        horizon = int(height * 0.55)
        center_x = width * 0.5

        self.create_line(
            0, horizon, width, horizon,
            fill=theme.GRID_COLOR,
            width=1,
        )

        for index in range(-8, 9):
            bottom_x = center_x + index * width * 0.085

            self.create_line(
                center_x, horizon,
                bottom_x, height,
                fill=theme.GRID_COLOR,
                width=1,
            )

        for index in range(1, 8):
            fraction = (index / 7.0) ** 1.8
            y = horizon + fraction * (height - horizon)

            color = (
                theme.GRID_ACCENT
                if index == 5
                else theme.GRID_COLOR
            )

            self.create_line(
                0, y, width, y,
                fill=color,
                width=1,
            )

        center_y = height * 0.46

        self.create_line(
            center_x - 10, center_y,
            center_x + 10, center_y,
            fill=theme.ACCENT_RED_DARK,
            width=1,
        )

        self.create_line(
            center_x, center_y - 10,
            center_x, center_y + 10,
            fill=theme.ACCENT_RED_DARK,
            width=1,
        )

    def _project(self, vertices, width, height):
        """Transform Y-up mesh coordinates into screen coordinates."""

        center = (
            vertices.min(axis=0) + vertices.max(axis=0)
        ) * 0.5

        points = vertices - center

        yaw = self.rot_angle
        pitch = self.pitch_angle

        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)

        # Rotate around the vertical Y axis.
        x = points[:, 0] * cy - points[:, 2] * sy
        z = points[:, 0] * sy + points[:, 2] * cy
        y = points[:, 1]

        # Rotate around the camera X axis.
        rotated_y = y * cp - z * sp
        depth = y * sp + z * cp

        rotated = np.column_stack((x, rotated_y, depth))

        extent = float(
            np.max(vertices.max(axis=0) - vertices.min(axis=0))
        )

        if not math.isfinite(extent) or extent <= 1e-12:
            return None, None

        scale = min(width, height) * 0.76 / extent

        screen = np.column_stack((
            rotated[:, 0] * scale + width * 0.5,
            -rotated[:, 1] * scale + height * 0.50,
        ))

        return screen, rotated

    def _draw_mesh(self, vertices, faces, colors, width, height):
        """Render actual filled triangles with depth and directional lighting."""

        projected, rotated = self._project(
            vertices,
            width,
            height,
        )

        if projected is None:
            return

        triangles = faces

        p0 = projected[triangles[:, 0]]
        p1 = projected[triangles[:, 1]]
        p2 = projected[triangles[:, 2]]

        # Calculate real 3D triangle normals.
        v0 = vertices[triangles[:, 0]]
        v1 = vertices[triangles[:, 1]]
        v2 = vertices[triangles[:, 2]]

        normals = np.cross(v1 - v0, v2 - v0)

        lengths = np.linalg.norm(normals, axis=1)
        valid = lengths > 1e-12

        normals[valid] /= lengths[valid, None]
        normals[~valid] = 0.0

        # Transform normals using the same camera rotation.
        yaw = self.rot_angle
        pitch = self.pitch_angle

        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)

        nx = normals[:, 0] * cy - normals[:, 2] * sy
        nz = normals[:, 0] * sy + normals[:, 2] * cy
        ny = normals[:, 1]

        rotated_normals = np.column_stack((
            nx,
            ny * cp - nz * sp,
            ny * sp + nz * cp,
        ))

        # Directional lighting with ambient illumination.
        light = np.array([-0.35, 0.65, 0.68])
        light /= np.linalg.norm(light)

        diffuse = np.maximum(
            np.sum(rotated_normals * light, axis=1),
            0.0,
        )

        lighting = np.clip(
            0.35 + diffuse * 0.65,
            0.30,
            1.0,
        )

        # Painter's algorithm: far triangles first.
        face_depth = rotated[triangles, 2].mean(axis=1)
        order = np.argsort(face_depth)

        for face_index in order:
            triangle = triangles[face_index]

            if colors is not None:
                base = colors[triangle].mean(axis=0)
            else:
                base = np.array([210.0, 74.0, 62.0])

            rgb = np.clip(
                base * lighting[face_index],
                0,
                255,
            ).astype(int)

            color = (
                f"#{rgb[0]:02x}"
                f"{rgb[1]:02x}"
                f"{rgb[2]:02x}"
            )

            a, b, c = projected[triangle]

            self.create_polygon(
                a[0], a[1],
                b[0], b[1],
                c[0], c[1],
                fill=color,
                outline=color,
                width=0,
            )

        # Subtle viewport information.
        self.create_text(
            14,
            14,
            text=(
                f"MESH VIEW  ·  "
                f"{len(vertices):,} VERTICES  ·  "
                f"{len(faces):,} FACES"
            ),
            anchor="nw",
            fill=theme.TEXT_MUTED,
            font=(theme.FONT_FAMILY, 8, "bold"),
        )

    def redraw(self) -> None:
        self.delete("all")

        width = self.winfo_width()
        height = self.winfo_height()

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

        self._draw_mesh(
            vertices,
            faces,
            colors,
            width,
            height,
        )

    def rotate_90(self) -> None:
        """Rotate the preview camera around the vertical axis."""

        self.rot_angle += math.radians(90)
        self.redraw()

    def close(self) -> None:
        """Stop scheduled animations before destroying the widget."""

        self._stop_idle_animation()
