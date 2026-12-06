"""A lightweight 3D canvas renderer using a Painter's Algorithm."""

import math
import tkinter as tk
from splatforgeply.ui import theme

class PreviewCanvas(tk.Canvas):
    def __init__(self, master):
        super().__init__(master, bg=theme.CARD_BG, highlightthickness=0)
        self.bind("<Configure>", self._on_resize)
        self.mesh_data = None
        self.rot_angle = math.radians(45)

    def set_mesh(self, vertices, faces):
        """Store the mesh. Decimate faces to keep Tkinter responsive."""
        if len(faces) > 8000:
            step = len(faces) // 8000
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

        center = (verts.min(axis=0) + verts.max(axis=0)) / 2
        size = (verts.max(axis=0) - verts.min(axis=0)).max()
        scale = min(w, h) / (size * 1.5)
        
        cos_r, sin_r = math.cos(self.rot_angle), math.sin(self.rot_angle)
        
        pts_2d = []
        z_depth = []
        for v in verts:
            v = v - center
            x = v[0] * cos_r - v[1] * sin_r
            y = v[0] * sin_r + v[1] * cos_r
            z = v[2]
            
            proj_x = x * scale + w/2
            proj_y = (y * 0.5 - z) * scale + h/2
            pts_2d.append((proj_x, proj_y))
            # Depth is roughly y (pitch) + z (height)
            z_depth.append(y * 0.5 - z)

        # Painter's algorithm: draw triangles from back to front
        face_depths = []
        for idx, f in enumerate(faces):
            d = (z_depth[f[0]] + z_depth[f[1]] + z_depth[f[2]]) / 3
            face_depths.append((d, idx))
        
        # Sort descending (larger depth = further away)
        face_depths.sort(key=lambda x: x[0], reverse=True)

        for d, idx in face_depths:
            f = faces[idx]
            p0, p1, p2 = pts_2d[f[0]], pts_2d[f[1]], pts_2d[f[2]]
            
            # Simple flat shading based on depth
            shade = 0.2 + 0.8 * (1.0 - (d / (size*1.5) + 0.5))
            shade = max(0.0, min(1.0, shade))
            
            # Mix a neon cyan/purple color
            r = int(30 * shade)
            g = int(240 * shade)
            b = int(255 * shade)
            color = f"#{r:02x}{g:02x}{b:02x}"
            
            self.create_polygon(p0, p1, p2, outline="", fill=color)

    def rotate_90(self):
        self.rot_angle += math.radians(90)
        self.redraw()