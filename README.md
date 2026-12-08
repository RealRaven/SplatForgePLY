# 🔨 SplatForgePLY

**The SplatForge for PLY → GLB.**
Turn 3D Gaussian Splatting `.ply` files into textured `.glb` meshes — locally, from scratch, on your machine.

[![CI](https://github.com/RealRaven/splatforgeply/actions/workflows/ci.yml/badge.svg)](https://github.com/RealRaven/splatforgeply/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/splatforgeply.svg)](https://pypi.org/project/splatforgeply/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

SplatForgePLY is a **fully self-contained** desktop and command-line tool that converts Gaussian Splatting `.ply` files into portable `.glb` models with either **vertex colors** or **baked textures**. Every parsing, meshing, UV-wrapping, PNG-encoding, and glTF-writing step is implemented **from scratch** — no `trimesh`, no `skimage`, no `xatlas`, no `Pillow`. The only external dependency is `numpy`.

<p align="center">
  <img src="docs/screenshot.png" alt="SplatForgePLY GUI" width="640">
</p>

---

## ✨ Why SplatForgePLY?

- 🧠 **From-scratch algorithms** — surface nets mesher, grid-hash nearest-neighbor, barycentric rasterizer, naive UV packer, all hand-written
- 📦 **From-scratch formats** — PLY parser, PNG encoder, glTF 2.0 binary writer, all implemented against the spec
- 🖱️ **Two front-ends** — desktop GUI (stdlib `tkinter`) and full-featured CLI
- 🎨 **Two export modes** — fast vertex colors or a baked PNG texture atlas
- ⚙️ **Quality presets** — fast / balanced / high-quality tuning in one flag
- 🔌 **Pluggable** — swap meshers, UV packers, or exporters via simple base classes
- 🔒 **100% local** — no network calls, no telemetry, no accounts
- 🐍 **Minimal deps** — just `numpy` (and optionally `tkinterdnd2` for native drag & drop)

---

## 🚀 Installation

### From PyPI (once published)

```bash
pip install splatforgeply
```

### From source (development)

```bash
git clone https://github.com/RealRaven/splatforgeply.git
cd splatforgeply

python -m venv .venv             # python3 -m venv .venv  
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -e .                 # installs the package + CLI
pip install -r requirements-dev.txt   # optional: test & lint tools
```

### Optional extras

```bash
pip install splatforgeply[dnd]   # native OS drag & drop in the GUI
pip install splatforgeply[dev]   # pytest, ruff, mypy, build tools
```

### 📦 1. Install CuPy (Optional)

```bash
# For CUDA 13.x
pip install cupy-cuda13x
# For CUDA 12.x
pip install cupy-cuda12x
# OR for CUDA 11.x
pip install cupy-cuda11x
```

---

## 🖥️ Quick Start

### CLI

```bash
# Bake a texture atlas (default, maximum compatibility)
splatforgeply scene.ply

# Vertex-colored GLB (fastest, smallest file)
splatforgeply scene.ply --mode vertex

# Pick a quality preset
splatforgeply scene.ply --preset high

# Explicit options
splatforgeply scene.ply -o output.glb --voxel 192 --texture 2048
```

### GUI

```bash
splatforgeply-gui
```

Then:

1. Click the drop zone (or drag & drop a `.ply` if the `[dnd]` extra is installed)
2. Choose **Vertex Colors** or **Baked Texture**
3. Adjust **voxel resolution** and **texture size** if needed
4. Click **Convert to GLB** — the output lands next to your input

### Python API

```python
from splatforgeply import convert

convert(
    "scene.ply",
    "scene.glb",
    mode="bake",
    voxel_resolution=128,
    texture_size=1024,
)
```

---

## 🏗️ Architecture

SplatForgePLY is a **layered pipeline**: parsing → voxelization → meshing → color transfer → UV unwrap → rasterization → packaging.

```
┌─────────────┐   ┌────────────┐   ┌──────────────┐   ┌───────────────┐
│  Splat PLY  │──▶│  Voxelizer │──▶│  Surface     │──▶│  Color        │
│  (.ply)     │   │  (density) │   │  Nets mesher │   │  transfer     │
└─────────────┘   └────────────┘   └──────────────┘   └───────┬───────┘
                                                               │
                                          ┌────────────────────┴───────────────────┐
                                          ▼                                        ▼
                                   ┌───────────────┐                        ┌────────────────┐
                                   │ Vertex Colors │                        │ Baked Texture  │
                                   │  exporter     │                        │  (UV + raster) │
                                   └───────┬───────┘                        └───────┬────────┘
                                           │                                        │
                                           └────────────────┬───────────────────────┘
                                                            ▼
                                              ┌─────────────────────────┐
                                              │   glTF 2.0 binary writer │
                                              │   (.glb)                 │
                                              └─────────────────────────┘
```

Every stage is a standalone module with a stable interface. Full details in [`docs/architecture.md`](docs/architecture.md).

---

## 📁 Project Structure

```
splatforgeply/
│
├── .github/                          GitHub Actions, issue & PR templates
│   ├── workflows/
│   │   ├── ci.yml                    Lint + test on push / PR
│   │   └── release.yml               PyPI publish on tag
│   ├── ISSUE_TEMPLATE/
│   └── PULL_REQUEST_TEMPLATE.md
│
├── docs/                             Long-form documentation
│   ├── architecture.md               Layer-by-layer design overview
│   ├── algorithms.md                 How each algorithm works + math
│   ├── formats.md                    PLY / PNG / glTF binary specs
│   ├── building.md                   Building executables
│   ├── plugins.md                    Writing custom meshers / exporters
│   ├── screenshot.png
│   └── assets/
│
├── examples/                         Runnable, self-contained scripts
│   ├── 01_basic_conversion.py        Convert with defaults
│   ├── 02_custom_preset.py           Define your own quality preset
│   ├── 03_batch_convert.py           Walk a folder and convert everything
│   └── 04_custom_mesher.py           Plug in your own mesher
│
├── scripts/                          Developer utilities (not shipped)
│   ├── build_exe.py                  PyInstaller packaging
│   ├── benchmark.py                  Time each pipeline stage
│   └── generate_test_ply.py          Synthesize a small test splat
│
├── tests/                            pytest suite
│   ├── conftest.py
│   ├── fixtures/
│   │   └── small_sample.ply
│   ├── test_ply_reader.py            Round-trip + edge cases
│   ├── test_ply_writer.py
│   ├── test_surface_nets.py          Watertight cube, sphere isosurfaces
│   ├── test_spatial_hash.py          Nearest neighbor correctness
│   ├── test_naive_uv.py              UV bounds, no overlap per tri
│   ├── test_png_writer.py            Opens with Python's zlib
│   ├── test_glb_writer.py            Validates against glTF JSON schema
│   ├── test_pipeline.py              End-to-end smoke test
│   ├── test_presets.py               JSON preset loading
│   └── test_cli.py                   argparse wiring
│
├── pyproject.toml                    Build metadata, deps, CLI entry points
├── requirements.txt                  Runtime deps (just `numpy`)
├── requirements-dev.txt              Test & lint deps
├── Makefile                          `make test`, `make lint`, `make build`
├── LICENSE                           MIT
├── CHANGELOG.md
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
│
└── src/
    └── splatforgeply/                The package itself
        │
        ├── __init__.py               Public API: `convert`, `__version__`
        ├── __main__.py               `python -m splatforgeply` entry
        ├── version.py                Single source of truth for the version
        ├── config.py                 Global defaults & option dataclasses
        ├── exceptions.py             Custom exception hierarchy
        ├── logging_setup.py          Consistent logger configuration
        ├── cli.py                    `splatforgeply` command-line entry
        │
        ├── core/                     Pipeline orchestration
        │   ├── pipeline.py           Ties every stage together
        │   ├── voxelizer.py          Points → density volume
        │   ├── smoother.py           Separable Gaussian blur (numpy)
        │   ├── color_transfer.py     Mesh verts ← nearest splat color
        │   └── jobs.py               Job objects: params, progress, cancel
        │
        ├── formats/                  All file I/O written from scratch
        │   ├── ply/
        │   │   ├── reader.py         Binary + ASCII PLY parser
        │   │   ├── writer.py         PLY writer (for debug / round-trip)
        │   │   ├── header.py         Header tokenizer
        │   │   └── properties.py     Type table + SH DC → RGB
        │   ├── gltf/
        │   │   ├── writer.py         glTF 2.0 binary (.glb) serializer
        │   │   ├── accessors.py      Accessor construction helpers
        │   │   ├── buffer_views.py   BufferView layout & padding
        │   │   └── materials.py      PBRMaterial + texture refs
        │   └── png/
        │       ├── encoder.py        RGBA → PNG bytes (zlib, stdlib)
        │       └── chunks.py         IHDR / IDAT / IEND chunk builder
        │
        ├── meshing/                  Surface extraction
        │   ├── base.py               Mesher abstract base class
        │   ├── surface_nets.py       Naive surface nets implementation
        │   └── mesh_utils.py         Winding, dedup, bounding helpers
        │
        ├── uvwrapping/               UV unwrap + texture baking
        │   ├── base.py               UVPacker abstract base class
        │   ├── naive_packer.py       Per-triangle square-atlas packer
        │   └── rasterizer.py         Barycentric color rasterizer
        │
        ├── spatial/                  Nearest-neighbor acceleration
        │   ├── hash_grid.py          Uniform grid hash
        │   └── kdtree.py             Optional KD-tree (fallback for sparse)
        │
        ├── ui/                       Desktop GUI (stdlib tkinter)
        │   ├── app.py                Main window & event loop
        │   ├── theme.py              Colors, fonts, constants
        │   ├── widgets/
        │   │   ├── drop_zone.py      Click-to-browse drop area
        │   │   ├── option_slider.py  Labeled slider widget
        │   │   └── status_bar.py     Progress + message line
        │   └── dialogs/
        │       └── about.py          About / version info dialog
        │
        └── presets/                  JSON quality presets
            ├── loader.py             Load + validate preset files
            ├── fast.json             Low voxel, small texture
            ├── balanced.json         Default settings
            └── high_quality.json     High voxel, large texture
```

---

## 🧩 Modules at a Glance

| Module | Responsibility | Key files |
|---|---|---|
| `formats/ply` | Parse/write PLY — binary & ASCII, RGB & SH-DC colors | `reader.py`, `properties.py` |
| `formats/png` | Encode RGBA to PNG using only `zlib` | `encoder.py`, `chunks.py` |
| `formats/gltf` | Serialize a mesh + texture to glTF 2.0 binary | `writer.py` |
| `core` | Orchestrate the pipeline; progress + cancellation | `pipeline.py`, `jobs.py` |
| `meshing` | Extract an isosurface from a density volume | `surface_nets.py` |
| `uvwrapping` | Unwrap a mesh into UVs; rasterize colors into an atlas | `naive_packer.py`, `rasterizer.py` |
| `spatial` | Fast nearest-neighbor queries | `hash_grid.py` |
| `ui` | Desktop GUI, widgets, dialogs | `app.py`, `widgets/` |
| `presets` | Ship-tuned quality presets | `*.json` |

Full design rationale in [`docs/architecture.md`](docs/architecture.md).

---

## ⚙️ Presets

Presets are JSON files under `src/splatforgeply/presets/`. Use one with `--preset`:

```bash
splatforgeply scene.ply --preset high
```

| Preset | Voxel res | Texture size | Best for |
|---|---|---|---|
| `fast` | 96 | 512 | Rapid previews, web viewers |
| `balanced` | 128 | 1024 | General use (default) |
| `high_quality` | 192 | 2048 | Final assets for DCC tools |

Add your own by dropping a `.json` file in the presets folder or by passing `--preset-file mypreset.json`.

---

## 🧪 Python API

```python
from splatforgeply import convert, ConversionJob

# Simple call
convert("scene.ply", "scene.glb", mode="bake")

# Full options
job = ConversionJob(
    input_path="scene.ply",
    output_path="scene.glb",
    mode="bake",              # "vertex" | "bake"
    voxel_resolution=128,
    texture_size=1024,
    smooth_sigma=1.0,
    preset=None,              # if set, overrides the three above
)
job.run()
print(f"Done: {job.result_path}")
```

Lower-level access if you want to drive the pipeline yourself:

```python
from splatforgeply.formats.ply import read_ply
from splatforgeply.core.voxelizer import voxelize
from splatforgeply.meshing.surface_nets import surface_nets

positions, colors = read_ply("scene.ply")
density, origin, spacing = voxelize(positions, resolution=128)
verts, faces = surface_nets(density, level=density.max() * 0.15,
                            spacing=spacing, origin=origin)
```

---

## 🛠️ Development

```bash
# Install editable + dev tools
pip install -e .
pip install -r requirements-dev.txt

# Run tests
make test          # or: pytest -q

# Lint & format
make lint          # ruff + mypy

# Build a wheel
make build         # outputs to dist/

# Package a standalone executable
python scripts/build_exe.py
```

Full instructions in [`docs/building.md`](docs/building.md).

### Testing

The suite includes unit tests for every format writer, algorithm, and CLI path, plus an **end-to-end smoke test** that runs the full pipeline on a synthetic PLY and validates the resulting GLB against the glTF 2.0 JSON schema.

```bash
pytest -q
pytest tests/test_glb_writer.py -v
```

---

## 🔌 Extending

Every algorithm is defined by an abstract base class. To swap the mesher, UV packer, or exporter:

1. Subclass the base class in `meshing/base.py`, `uvwrapping/base.py`, or write a new `formats/*/writer.py`
2. Register it in `core/pipeline.py` (or pass it as an argument)
3. Add tests for the new implementation

See [`docs/plugins.md`](docs/plugins.md) and [`examples/04_custom_mesher.py`](examples/04_custom_mesher.py).

---

## 🧰 Dependencies

| Package | Purpose | Required? |
|---|---|---|
| `numpy` | Numeric arrays throughout | **Yes** — the only mandatory dep |
| `tkinterdnd2` | Native OS drag & drop in the GUI | Optional (`[dnd]` extra) |
| `pytest`, `ruff`, `mypy` | Testing & quality tools | Optional (`[dev]` extra) |

Everything else — `tkinter`, `zlib`, `struct`, `json`, `argparse` — is in the Python standard library.

---

## 📊 Export Modes

| | **Vertex Colors** | **Baked Texture** |
|---|---|---|
| **File size** | 🟢 Small | 🟡 Larger (PNG atlas embedded) |
| **Compatibility** | 🟢 Modern viewers | 🟢 Universal — Blender, Unity, Unreal, any glTF tool |
| **Speed** | 🟢 Fast | 🟡 Slower (UV + rasterization) |
| **Visual quality** | 🟡 Interpolated per-vertex | 🟢 Full texture resolution |
| **Best for** | Web previews, quick assets | Final deliverables, game engines |

---

## ⚠️ Known Limitations

- **Surface nets output is slightly blockier than marching cubes** — visually indistinguishable on organic splat scenes, but sharp architectural edges will show minor aliasing at low voxel resolution.
- **Naive UV packing wastes ~50% of the atlas.** A denser packer is on the roadmap.
- **CPU only.** No GPU acceleration yet.
- **No PBR material authoring** — baked output uses a base-color texture with default metallic/roughness.
- **Very large splats (>5M gaussians)** may be slow at high voxel resolutions — use `--preset fast` or reduce `--voxel`.

---

## 🗺️ Roadmap

- [ ] Denser UV atlas packer (rectangular bin packing)
- [ ] Mesh decimation (quadric error metrics)
- [ ] Normal maps baked from splat orientation
- [ ] Batch / folder mode in the GUI
- [ ] GPU acceleration via `cupy` (optional extra)
- [ ] Plugin discovery via entry points
- [ ] Standalone `.exe` / `.app` release artifacts
- [ ] Web demo (WASM build of the pipeline)

---

## 🤝 Contributing

Contributions are very welcome! Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md) first.

```bash
# Typical flow
git checkout -b feature/atlas-packer
# ...write code + tests...
pytest -q && ruff check . && mypy src/
git commit -m "feat: add rectangular atlas packer"
git push origin feature/atlas-packer
# open a PR
```

---

## 📜 License

**MIT License** — see [`LICENSE`](LICENSE). Free for personal and commercial use.

---

## 🙏 Standing on Shoulders

SplatForgePLY deliberately reimplements common algorithms and formats rather than depending on existing libraries. That said, the designs are informed by decades of open research and tools worth crediting:

- **Surface nets** — Mikola Lysenko and the voxel-meshing community
- **glTF 2.0** — Khronos Group
- **PNG** — W3C / IETF RFC 2083
- **PLY format** — Greg Turk & the original Stanford scanner docs
- **3DGS** — Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering* (SIGGRAPH 2023)

Their work made this project possible. The implementation here is ours.

---

<p align="center">
  <i>Made with ❤️ for the Gaussian Splatting community.</i>
</p>
