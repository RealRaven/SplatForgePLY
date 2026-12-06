"""A lightweight 3D canvas renderer using a Painter's Algorithm."""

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

    def set_mesh(self, vertices, faces, colors):
        """Store the mesh. Decimate faces to keep Tkinter responsive."""
        if len(faces) > 15000:
            step = len(faces) // 15000
            faces = faces[::step]
            
        # Ensure colors are in 0-255 range if they are floats
        if colors is not None and colors.max() <= 1.0:
            colors = (colors * 255).astype(np.uint8)
            
        self.mesh_data = (vertices, faces, colors)
        self.redraw()

    def _on_resize(self, event):
        self.redraw()

    def redraw(self):
        self.delete("all")
        if not self.mesh_data:
            return

        verts, faces, colors = self.mesh_data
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
            z_depth.append(y * 0.5 - z)

        # Painter's algorithm: draw triangles from back to front
        face_depths = []
        for idx, f in enumerate(faces):
            d = (z_depth[f[0]] + z_depth[f[1]] + z_depth[f[2]]) / 3
            face_depths.append((d, idx))
        
        face_depths.sort(key=lambda x: x[0], reverse=True)

        for d, idx in face_depths:
            f = faces[idx]
            p0, p1, p2 = pts_2d[f[0]], pts_2d[f[1]], pts_2d[f[2]]
            
            if colors is not None:
                # Average the colors of the 3 vertices for this triangle
                avg_c = (colors[f[0]] + colors[f[1]] + colors[f[2]]) / 3.0
                r, g, b = int(avg_c[0]), int(avg_c[1]), int(avg_c[2])
            else:
                r, g, b = 0, 240, 255 # Fallback cyan
                
            # Simple flat shading based on depth (darker in the back)
            shade = 0.4 + 0.6 * (1.0 - (d / (size*1.5) + 0.5))
            shade = max(0.0, min(1.0, shade))
            
            r = int(r * shade)
            g = int(g * shade)
            b = int(b * shade)
            color = f"#{r:02x}{g:02x}{b:02x}"
            
            # outline=color fills the tiny anti-aliasing gaps between triangles
            self.create_polygon(p0, p1, p2, outline=color, fill=color)

    def rotate_90(self):
        self.rot_angle += math.radians(90)
        self.redraw()