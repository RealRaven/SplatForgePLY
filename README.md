## 🚀 Version 0.2.0 Beta — Development Roadmap

Branch: `feat/v0.2.0---beta`

### Quality & Stability
- [x] Fix isolated mesh-color smoothing so both regression tests pass without `xfail`.
- [x] Preserve existing GLB export quality and backward compatibility.

### Additional Export Formats
- [x] Add FBX export for reconstructed PLY Gaussian Splat meshes.
- [x] Add OBJ export with corresponding MTL and texture files (vertex-color fallback when no safe atlas fits).
- [x] Add an export-format selector for GLB, FBX, and OBJ.

### Batch Processing
- [x] Support uploading multiple PLY files at once.
- [x] Support uploading ZIP archives containing PLY files.
- [x] Add an output destination selector for batch ZIP exports.
- [x] Automatically process and package all resulting models into the selected ZIP.
- [x] Preserve original filenames for exported models.
- [x] Add batch progress tracking and per-file error reporting.
- [x] Allow batch processing without opening or rendering the 3D preview.

### Future Development — Version 3
- [ ] Explore integration of locally trained AI models and custom AI-assisted workflows.


# 🔨 SplatForgePLY

<p align="center">
  <img src="docs/banner.png" alt="SplatForgePLY banner — metallic chess pieces reconstructed from Gaussian Splats" width="100%">
</p>

<p align="center">
  <strong>Convert 3D Gaussian Splatting PLY files into GLB meshes.</strong>
</p>

<p align="center">
  <a href="https://github.com/RealRaven/SplatForgePLY/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+"></a>
  <a href="https://numpy.org/"><img src="https://img.shields.io/badge/numpy-1.24%2B-013243.svg" alt="NumPy"></a>
  <img src="https://img.shields.io/badge/status-alpha-orange.svg" alt="Status: Alpha">
  <img src="https://img.shields.io/badge/GPU-optional%20CuPy-76B900.svg" alt="Optional CUDA">
  <img src="https://img.shields.io/badge/GUI-Tkinter%20%2B%20CustomTkinter-ff69b4.svg" alt="Desktop GUI">
  <img src="https://img.shields.io/badge/from--scratch-no%20trimesh%20%2F%20xatlas%20%2F%20Pillow-success.svg" alt="From scratch">
</p>

SplatForgePLY is a **local** Python application and command-line tool that reconstructs triangle meshes from 3D Gaussian Splatting (3DGS) PLY files. It exports GLB, FBX, and OBJ assets, including OBJ material and texture sidecars. It provides two output modes: **vertex colors** or a **baked PNG texture**.

The reconstruction and export pipeline is implemented with Python and NumPy, including project-owned PLY parsing, Gaussian-aware voxelization, Surface Nets mesh extraction, color transfer, UV chart generation, texture rasterization, PNG encoding, and GLB writing. CUDA acceleration is available as an optional backend for voxelization through CuPy; the CPU/NumPy backend remains available independently.

SplatForgePLY runs **locally**. It does not require a cloud service, an AI account, or a network connection to convert a model.

> **Project status:** Alpha. Results depend on source splat quality, reconstruction settings, voxel resolution, and texture-atlas capacity. The output is a reconstructed triangle mesh, not a reproduction of the original real-time Gaussian Splatting renderer.

---

## ✨ Features

- 📄 Read ASCII, binary little-endian, and binary big-endian PLY files
- 🎨 Decode vertex positions, RGB or DC color values, opacity, anisotropic scale, and rotation attributes used by Gaussian Splatting files
- 📦 Build a density volume from Gaussian attributes or from point-only PLY input
- 🕸️ Extract a triangle surface with the project's NumPy-based Surface Nets mesher
- 🧹 Clean up small islands, outlier triangles, and degenerate faces
- ✨ Apply optional shape-preserving Taubin mesh smoothing
- 🎨 Transfer source colors to the reconstructed mesh and optionally smooth vertex colors
- 🖼️ Export GLB files with vertex colors or a baked PNG texture
- 🧩 Export reconstructed meshes as FBX or textured OBJ + MTL + PNG
- 📦 Batch-convert multiple PLY files or PLY files inside ZIP archives without opening the 3D preview
- 🗜️ Package selected formats (GLB, FBX, OBJ, or all three) into one output ZIP with a per-file conversion report
- 🗺️ Generate connected UV charts, pack them into a texture atlas, and rasterize triangle colors into the atlas
- ⚡ Select **Auto**, **CPU**, or **GPU** for the voxelization backend
- 🎛️ Adjust reconstruction, color, texture, and transform settings in the desktop GUI or CLI
- 💾 Save intermediate meshes and arrays to inspect individual pipeline stages
- 👀 Preview the generated mesh in the desktop application before saving the GLB

The core numerical dependency is **NumPy**. The project does **not** require `trimesh`, `scikit-image`, `xatlas`, or `Pillow`.

---

## 📸 Screenshots

<p align="center">
  <img src="docs/ui.png" alt="SplatForgePLY desktop GUI — live viewport and control deck" width="100%">
  <br>
  <em>Desktop GUI: live viewport + single-page control deck (geometry, color, texture, transform, pipeline options)</em>
</p>

---

## 📋 Requirements

- Python 3.10 or newer
- NumPy 1.24 or newer
- Tkinter for the desktop GUI (often included with Python; some Linux distributions package it separately)

The following packages are optional and are already declared as project extras:

| Extra | Packages | Purpose |
|---|---|---|
| `gui` | `customtkinter`, `tkinterdnd2` | Desktop interface and drag-and-drop input |
| `dev` | `pytest`, `pytest-cov`, `ruff`, `mypy`, `build` | Tests, linting, type checking, and packaging |

CuPy is **not** a mandatory dependency. It is only needed when using CUDA acceleration.

---

## 🚀 Installation

### 1. Get the source

```bash
git clone https://github.com/RealRaven/SplatForgePLY.git
cd SplatForgePLY
```

### 2. Create and activate a virtual environment

**Linux / macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install the application

For the command-line tool:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

For the desktop GUI:

```bash
python -m pip install -e ".[gui]"
```

For development and GUI work:

```bash
python -m pip install -e ".[gui,dev]"
```

On Debian or Ubuntu, install the system Tkinter package if Python reports that `tkinter` is missing:

```bash
sudo apt install python3-tk
```

The GUI extra installs the Python packages used by the existing interface. It does not install a separate Tk system package.

---

## ⚙️ CPU and GPU backends

The application keeps both compute paths:

| Setting | Behavior |
|---|---|
| **Auto** | Uses CUDA when CuPy can initialize and access a CUDA device; otherwise uses CPU. |
| **CPU** | Forces the NumPy implementation. No CUDA installation is needed. |
| **GPU** | Requires CuPy and a working CUDA environment. If CUDA is unavailable, conversion stops with an explanatory error rather than silently switching to CPU. |

### What runs on the GPU?

The optional CUDA backend accelerates the point/Gaussian-to-voxel accumulation stage. Gaussian input decoding and some setup calculations remain on the CPU. The resulting density volume is transferred back to NumPy for the remaining pipeline stages.

The following stages currently run on the CPU using NumPy:

- Density smoothing
- Surface Nets mesh extraction
- Mesh cleanup and Taubin smoothing
- Color transfer and color smoothing
- UV chart generation and atlas packing
- Texture rasterization and PNG encoding
- glTF/GLB assembly and writing

GPU selection therefore accelerates part of conversion; it does **not** make the complete pipeline CUDA-based.

### Enable CUDA

Install a CuPy build that matches the CUDA runtime and NVIDIA driver available on your machine. Follow the installation instructions for your CUDA environment in the [CuPy documentation](https://docs.cupy.dev/en/stable/install.html). CuPy is intentionally not included in the mandatory dependencies, so CPU-only installations remain lightweight.

After installing CuPy in the same virtual environment as SplatForgePLY, select **GPU** or **Auto** in the GUI, or pass `--device gpu` / `--device auto` to the CLI.

Examples:

```bash
# Force CPU
splatforgeply model.ply --device cpu

# Use CUDA when available, otherwise CPU
splatforgeply model.ply --device auto

# Require CUDA; fail if it is unavailable
splatforgeply model.ply --device gpu
```

---

## 🖥️ Launch the desktop GUI

```bash
splatforgeply-gui
```

Alternatively:

```bash
python -m splatforgeply.ui.app
```

### Typical GUI workflow

1. Start SplatForgePLY.
2. Select a `.ply` file for a single-model preview, or select/drop a `.zip` archive containing multiple `.ply` files.
3. Choose **Baked Texture** or **Vertex Colors**.
4. Select **Auto**, **CPU**, or **GPU**.
5. Adjust the mesh, color, texture, and transform settings as needed.
6. For one PLY file, select **BUILD GLB** to generate the preview. Use the format selector and **EXPORT** button to save GLB, FBX, OBJ, or **ALL (ZIP)**.
7. For batch conversion, choose **GLB**, **FBX**, **OBJ**, or **ALL** in the format selector, then click **BATCH → ZIP**. Alternatively, load a ZIP and click **CONVERT ZIP**. Choose the destination ZIP filename when prompted.
8. The batch job converts every PLY found in the selected ZIP(s), or every individually selected PLY, without rendering the 3D preview. The resulting ZIP contains the requested model files, OBJ `.mtl` and texture `.png` sidecars when applicable, and `conversion-report.txt` with successful and failed files.

The preview is intended for a quick visual check; it is not a full 3D renderer. The application reduces the number of displayed faces for large previews to keep the interface responsive.

Changing the selected input file clears the previous preview and disables saving the previous result.

### GUI starting settings

The GUI starts with baked-texture output, **Auto** device selection, a voxel resolution of 576, and a 4096px texture size. Its single-page control deck groups output/device, geometry, surface color, texture finishing, transform, and pipeline options without tabs. The texture control uses discrete power-of-two steps: **128, 256, 512, 1024, 2048, 4096, 8192, 16384, and 32768px**. Every step doubles the previous size. These are starting values, not universal quality recommendations; larger atlases can require substantially more memory.

---

## 📦 Batch ZIP conversion API

The batch API accepts individual PLY files and ZIP archives containing PLY files. It can export one format or all three formats in a single output archive, without creating a 3D preview:

```python
from splatforgeply import convert_batch_to_zip

result = convert_batch_to_zip(
    inputs=["models.zip"],
    output_zip="converted_models.zip",
    export_formats="all",  # or "glb", "fbx", "obj"
    device="cpu",
)

print("Converted:", result["completed"])
print("Errors:", result["errors"])
print("Archive:", result["archive_path"])
```

The output ZIP preserves folders from the input archive and contains OBJ material/texture sidecars as needed. Failed models are reported individually; successfully converted models remain in the archive.

---

## 💻 Command-line usage

The installed command is `splatforgeply`.

Show all options:

```bash
splatforgeply --help
```

Convert a PLY to a vertex-colored GLB:

```bash
splatforgeply model.ply
```

Choose an output filename:

```bash
splatforgeply model.ply --output model_mesh.glb
```

Bake a texture instead of exporting vertex colors:

```bash
splatforgeply model.ply --bake --texture-size 4096
```

Choose the compute backend and voxel resolution:

```bash
splatforgeply model.ply --device auto --resolution 384
```

Use a quality preset and explicitly request baked-texture output:

```bash
splatforgeply model.ply --preset high_quality --bake --device auto
```

Adjust reconstruction and mesh smoothing:

```bash
splatforgeply model.ply \
  --resolution 384 \
  --opacity-threshold 0.05 \
  --support-sigma 3.0 \
  --smooth 0.0 \
  --mesh-smoothing 1
```

Apply rotations in degrees:

```bash
splatforgeply model.ply --rotate-x 90 --rotate-y 0 --rotate-z 180
```

Enable simple lighting during texture/color preparation:

```bash
splatforgeply model.ply --bake --lighting
```

The CLI defaults to vertex-color output unless `--bake` is supplied. Device selection defaults to `auto`.

### Texture-size defaults

Texture-size defaults currently differ between the interfaces:

- The GUI texture control starts at **4096px** and offers power-of-two sizes from **128px to 32768px**.
- The direct CLI and Python API default to **18432px** when no preset or explicit texture size is supplied.
- The built-in presets specify their own texture sizes.

For predictable memory use, pass `--texture-size` explicitly when using the CLI. A square RGBA atlas uses four times as many pixels when each dimension is doubled, so a 4096px atlas requires approximately four times the pixel storage of a 2048px atlas.

---

## 🎚️ Quality presets

The built-in JSON presets are stored in `src/splatforgeply/presets/`.

| Preset | Voxel resolution | Texture size | Volume smoothing | Intended use |
|---|---:|---:|---:|---|
| `fast` | 64 | 512px | 1.5 | Quick iterations and lower resource use |
| `balanced` | 128 | 1024px | 1.0 | General-purpose starting point |
| `high_quality` | 192 | 2048px | 0.8 | Higher detail and larger texture atlas |

Use a preset with:

```bash
splatforgeply model.ply --preset balanced
```

Presets provide starting conversion parameters; they are not guarantees of a particular visual result. In the CLI, add `--bake` when you want a texture-baked GLB. The device can still be selected with `--device`.

---

## 🎨 Output modes

### Vertex colors

Vertex-color mode stores the transferred RGB values in the GLB mesh's vertex-color attribute. It skips UV generation, atlas packing, PNG generation, and texture baking. It is often the more memory-efficient option and is useful for checking geometry and transferred colors independently of UV layout.

### Baked texture

Baked-texture mode creates UV charts for the reconstructed mesh, packs the charts into a square atlas, rasterizes vertex colors across the UV triangles, encodes the atlas as PNG, and embeds the PNG in the GLB.

The GUI also provides two optional texture-finishing controls:

- **Texture blur passes** — applies a small chart-aware blur to the baked atlas (0–5 passes); only texels from the same UV island are blended.
- **Extra edge-smear padding** — extends each chart’s edge colors farther into its reserved UV margin (0–8 pixels) to help reduce visible seams.

Both settings default to zero and affect baked-texture mode only. Increasing edge-smear padding also reserves more space during atlas packing, so dense chart layouts may need a larger texture.

Dense meshes can generate many UV charts. The packer checks whether the minimum chart rectangles can fit before searching for a larger usable chart scale, and it reports the chart count, atlas size, and padding when the minimum layout cannot fit. A larger atlas may help, but it also increases memory use and output size. If the atlas still cannot fit, reduce voxel resolution or use vertex-color mode.

---

## 🐍 Python API

The package exposes `convert()` and `read_ply()` from `splatforgeply`.

```python
from splatforgeply import convert

# Write a vertex-colored GLB file.
glb_bytes, vertices, faces, colors = convert(
    "model.ply",
    output_path="model.glb",
    mode="vertex",             # "vertex" or "bake"
    device="auto",             # "auto", "cpu", or "gpu"
    voxel_resolution=384,
    opacity_threshold=0.05,
    support_sigma=3.0,
    smooth_sigma=0.0,
    mesh_smoothing=1,
)
```

To generate a baked-texture GLB, set `mode="bake"` and choose a `texture_size`:

```python
from splatforgeply import convert

glb_bytes, vertices, faces, colors = convert(
    "model.ply",
    output_path="model_textured.glb",
    mode="bake",
    device="auto",
    voxel_resolution=384,
    texture_size=4096,
    texture_blur_iterations=0,  # 0–5; chart-aware blur passes
    texture_smear_padding=0,     # 0–8; extra UV edge-smear pixels
)
```

When `output_path=None`, `convert()` returns the GLB bytes and mesh arrays without writing a file:

```python
glb_bytes, vertices, faces, colors = convert(
    "model.ply",
    output_path=None,
    voxel_resolution=128,
)
```

The returned tuple contains:

1. `glb_bytes` – the generated GLB file as `bytes`.
2. `vertices` – reconstructed mesh vertex positions.
3. `faces` – triangle indices.
4. `colors` – transferred vertex colors.

The `read_ply()` convenience function returns positions and colors. The internal `read_gaussians()` function exposes the decoded Gaussian attributes used by the reconstruction pipeline.

---

## 🐞 Debugging and intermediate files

Enable **Save intermediate pipeline steps** in the GUI, or pass `save_pipeline_steps=True` to `convert()`.

The application creates a sibling directory named `<input_name>_steps` next to the source PLY. Depending on the input type and selected output mode, it can contain:

| File | Contents |
|---|---|
| `01_gaussian_input.npz` | Decoded Gaussian positions and colors |
| `02_density_field.npz` | Voxel density field, origin, and spacing |
| `03_surface_raw.ply` | Raw Surface Nets mesh |
| `04_mesh_cleaned.ply` | Mesh after cleanup |
| `05_mesh_smoothed.ply` | Mesh after optional smoothing |
| `06_colors_transferred_raw.ply` | Transferred colors before color smoothing (Gaussian PLY path) |
| `07_vertex_colors_final.ply` / `.npz` | Final vertex colors and normals |
| `08_uv_unwrapped_mesh.ply` / `08_uv_data.npz` | UV-split mesh and atlas coordinates (bake mode) |
| `09_texture_atlas.png` / `.npz` | Baked texture (bake mode) |
| `10_final_output.glb` | Final generated GLB |

Debug output can be large, especially at high voxel resolutions or texture sizes. Disable it when it is no longer needed.

---

## 🔄 Pipeline overview

```text
Input PLY
   |
   v
Parse vertex and Gaussian attributes
   |
   v
Build density volume (NumPy CPU or optional CuPy CUDA)
   |
   v
Optional density smoothing (NumPy)
   |
   v
Surface Nets mesh extraction
   |
   v
Mesh cleanup and optional Taubin smoothing
   |
   v
Transfer source colors and optional color smoothing
   |
   +-------------------------------+
   |                               |
   v                               v
Vertex-color GLB              UV chart generation
                                   |
                                   v
                              Atlas packing
                                   |
                                   v
                         Barycentric texture rasterization
                                   |
                                   v
                               PNG encoding
   |                               |
   +---------------+---------------+
                   |
                   v
             glTF / GLB writer
                   |
                   v
              Output model.glb
```

---

## 📁 Project structure

```text
SplatForgePLY/
├── src/splatforgeply/
│   ├── cli.py                 # Command-line interface
│   ├── config.py              # Conversion options and defaults
│   ├── core/
│   │   ├── color_transfer.py  # Transfer and smooth surface colors
│   │   ├── device.py          # Auto / CPU / optional CUDA selection
│   │   ├── pipeline.py        # End-to-end conversion
│   │   ├── smoother.py        # Density-volume smoothing
│   │   ├── transform.py       # Gaussian validation and transforms
│   │   └── voxelizer.py       # Point and Gaussian voxelization
│   ├── formats/
│   │   ├── gltf/              # glTF and GLB writer
│   │   ├── ply/               # PLY reader, properties, and writer
│   │   └── png/               # PNG encoder and chunks
│   ├── meshing/               # Surface Nets and mesh utilities
│   ├── presets/               # JSON quality presets
│   ├── spatial/               # NumPy spatial hash grid
│   ├── ui/                    # Desktop application and widgets
│   └── uvwrapping/            # UV chart generation, packer, rasterizer, texture filters
├── tests/                     # Automated tests
├── docs/                      # Banner, UI screenshots, extra assets
├── pyproject.toml             # Package metadata and optional extras
├── requirements.txt
├── requirements-dev.txt
├── Makefile
└── README.md
```

---

## 🛠️ Development

Install the development tools (and GUI dependencies if you are working on the desktop application):

```bash
python -m pip install -e ".[gui,dev]"
```

Run the test suite:

```bash
pytest -q
```

Run Ruff:

```bash
ruff check .
```

Build a wheel:

```bash
python -m build
```

The project uses pytest for automated tests and Ruff for lint checks. Keep the NumPy CPU path working when changing device-specific code; GPU support is optional and must not become a requirement for CPU-only installations.

---

## ⚠️ Known limitations

- **Partial GPU acceleration:** CUDA is currently used for voxelization only. Mesh extraction, mesh processing, color transfer, UV generation, rasterization, PNG encoding, and GLB writing remain CPU/NumPy operations.
- **Voxel resolution and memory:** the density volume is cubic. Increasing resolution increases memory and processing cost rapidly; use the lowest resolution that preserves the geometry you need.
- **Surface detail:** Surface Nets reconstructs a voxel-derived surface. Small steps can remain on curved or thin features, particularly at lower voxel resolutions.
- **UV atlas capacity:** dense meshes may need wider UV chart grouping. The unwrapper now retries progressively wider normal cones while checking for UV overlap; if no safe atlas fits, GLB and OBJ preserve the mesh using vertex colors instead of failing the conversion.
- **Texture memory:** an RGBA atlas grows with the square of its side length. Higher texture sizes increase peak memory, GLB size, and texture-processing time.
- **Color fidelity:** transferred colors are based on the attributes decoded from the PLY. The output is not a full view-dependent 3DGS renderer and does not reproduce every effect of the original splat viewer.
- **Preview renderer:** the GUI preview is a lightweight canvas-based mesh preview intended for quick inspection, not a replacement for Blender or a dedicated 3D viewer.

---

## 📜 License

SplatForgePLY is released under the MIT License. See [LICENSE](LICENSE) for the license text.

---

## 🔗 Links

- [Source repository](https://github.com/RealRaven/SplatForgePLY)
- [Issue tracker](https://github.com/RealRaven/SplatForgePLY/issues)

## Batch and additional exports

The desktop application includes a batch export workflow for multiple `.ply`
files and `.zip` archives containing PLY files. Choose an output directory and
select GLB, FBX, or OBJ. Batch conversion runs without opening the 3D preview,
keeps each source basename, reports per-file failures, and continues processing
remaining inputs. OBJ exports include an MTL and a generated PNG texture atlas when an atlas fits; otherwise the OBJ keeps per-vertex colors and the MTL explains the fallback.
The standalone Python API is `splatforgeply.batch.convert_batch(...)`.

OBJ and ASCII FBX writers are dependency-free. GLB remains the default output
and continues to use the existing GLB writer and conversion pipeline.
