"""A lightweight 3D canvas renderer with diffuse lighting."""

import math
import tkinter as tk
import numpy as np
from splatforgeply.ui import theme

class PreviewCanvas(tk.Canvas):
    def __init__(self, master):
        super().__init__(master, bg="#121020", highlightthickness=0) # Slightly lighter bg
        self.bind("<Configure>", self._on_resize)
        self.mesh_data = None
        self.rot_angle = math.radians(45)

    def set_mesh(self, vertices, faces, colors):
        """Store the mesh. Decimate faces to keep Tkinter responsive."""
        # Tkinter struggles above ~8,000 individual polygons
        if len(faces) > 8000:
            step = len(faces) // 8000
            faces = faces[::step]
            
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

        # 1. Center and scale the mesh
        center = (verts.min(axis=0) + verts.max(axis=0)) / 2
        size = (verts.max(axis=0) - verts.min(axis=0)).max()
        scale = min(w, h) / (size * 1.5)
        
        # 2. Rotate and project vertices to 2D
        cos_r, sin_r = math.cos(self.rot_angle), math.sin(self.rot_angle)
        
        pts_2d = []
        z_depths = []
        for v in verts:
            v = v - center
            x = v[0] * cos_r - v[1] * sin_r
            y = v[0] * sin_r + v[1] * cos_r
            z = v[2]
            
            proj_x = x * scale + w/2
            proj_y = (y * 0.5 - z) * scale + h/2
            pts_2d.append((proj_x, proj_y))
            z_depths.append(y * 0.5 - z) # Depth for sorting

        pts_2d = np.array(pts_2d)

        # 3. Calculate face normals for lighting
        p0 = pts_2d[faces[:, 0]]
        p1 = pts_2d[faces[:, 1]]
        p2 = pts_2d[faces[:, 2]]
        
        # 2D cross product equivalent (z-component of 3D cross product)
        normals = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
        
        # Normalize normals to -1..1 range for lighting
        normal_len = np.abs(normals) + 1e-6
        normals = normals / normal_len
        
        # Simple directional light coming from top-left
        light_intensity = np.abs(normals * -0.8 + 0.2) 
        light_intensity = np.clip(light_intensity, 0.3, 1.0)

        # 4. Sort faces back-to-front
        face_z = (z_depths[faces[:, 0]] + z_depths[faces[:, 1]] + z_depths[faces[:, 2]]) / 3
        sort_indices = np.argsort(face_z)[::-1] # Largest depth first

        # 5. Draw the triangles
        for idx in sort_indices:
            p0 = pts_2d[faces[idx, 0]]
            p1 = pts_2d[faces[idx, 1]]
            p2 = pts_2d[faces[idx, 2]]
            
            if colors is not None:
                avg_c = (colors[faces[idx, 0]] + colors[faces[idx, 1]] + colors[faces[idx, 2]]) / 3.0
                base_r, base_g, base_b = avg_c[0], avg_c[1], avg_c[2]
            else:
                base_r, base_g, base_b = 0, 240, 255
                
            # Apply diffuse lighting
            shade = light_intensity[idx]
            r = int(base_r * shade)
            g = int(base_g * shade)
            b = int(base_b * shade)
            
            color = f"#{r:02x}{g:02x}{b:02x}"
            
            # Draw polygon
            self.create_polygon(
                p0[0], p0[1], p1[0], p1[1], p2[0], p2[1],
                outline=color, fill=color
            )

    def rotate_90(self):
        self.rot_angle += math.radians(90)
        self.redraw()