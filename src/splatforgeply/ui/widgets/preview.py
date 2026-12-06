"""A lightweight isometric 3D canvas renderer."""
import math
import tkinter as tk
import numpy as np
from splatforgeply.ui import theme

class PreviewCanvas(tk.Canvas):
    def __init__(self, master):
        super().__init__(master, bg=theme.CARD_BG, highlightthickness=0)
        self.bind("<Configure>", self._on_resize)
        self.mesh_data = None
        self.rot_angle = math.radians(45)

    def set_mesh(self, vertices, faces):
        """Store the mesh and trigger a redraw. Decimate if too many faces."""
        # To keep Tkinter responsive, only draw a subset of faces if massive
        if len(faces) > 5000:
            step = len(faces) // 5000
            faces = faces[::step]
        self.mesh_data = (vertices, faces)
        self.redraw()

    def _on_resize(self, event):
        self.redraw()

    def redraw(self):
        self.delete("all")
        if not self.mesh_data:
            return

        verts, faces = self.mesh_data
        w, h = self.winfo_width(), self.winfo_height()
        if w < 10 or h < 10: return

        # Center and scale
        center = (verts.min(axis=0) + verts.max(axis=0)) / 2
        size = (verts.max(axis=0) - verts.min(axis=0)).max()
        scale = min(w, h) / (size * 1.5)
        
        # Simple isometric rotation
        cos_r, sin_r = math.cos(self.rot_angle), math.sin(self.rot_angle)
        
        # Project to 2D
        pts_2d = []
        for v in verts:
            v = v - center
            # Rotate around Z (yaw)
            x = v[0] * cos_r - v[1] * sin_r
            y = v[0] * sin_r + v[1] * cos_r
            z = v[2]
            # Isometric projection (pitch)
            proj_x = x * scale + w/2
            proj_y = (y * 0.5 - z) * scale + h/2
            pts_2d.append((proj_x, proj_y))

        # Draw wireframe/faces
        for f in faces:
            p0, p1, p2 = pts_2d[f[0]], pts_2d[f[1]], pts_2d[f[2]]
            self.create_polygon(p0, p1, p2, outline=theme.ACCENT_CYAN, fill="", width=1)

    def rotate_90(self):
        self.rot_angle += math.radians(90)
        self.redraw()