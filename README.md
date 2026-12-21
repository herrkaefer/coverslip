# <img src="assets/logo.svg" width="34" height="34" align="absmiddle" alt="Coverslip logo" /> Coverslip

[![Live Demo](https://img.shields.io/badge/demo-coverslip.up.railway.app-2dd4bf.svg)](https://coverslip.up.railway.app)
[![CI](https://github.com/herrkaefer/coverslip/actions/workflows/ci.yml/badge.svg)](https://github.com/herrkaefer/coverslip/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An online-ImageJ style **cell / nuclei segmentation & counting** workbench built on a pluggable PyTorch → ONNX → async FastAPI platform.

> **Live Demo**: **https://coverslip.up.railway.app** — try bundled samples or upload your own microscopy image, switch models, tune thresholds, export CSV/PNG, and inspect live SQL telemetry.
>
> **Disclaimer**: Research & educational tool only — **not a medical device** and not for clinical diagnosis. Uploaded images are not stored.

![Coverslip Web UI showing ResNet34-UNet ONNX instance segmentation overlay, quantitative KPI cards, and per-cell measurement table](assets/screenshot-ui.png)

## Quick Start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/) (or Docker).

### 1. Run locally

```bash
git clone https://github.com/herrkaefer/coverslip.git
cd coverslip

# Install dependencies (add --group dev for training and tests)
uv sync --frozen

# Download pre-trained ONNX weights (SHA256 verified)
uv run python scripts/download_models.py \
  --manifest models_manifest.json --output-dir artifacts/exported

# Start the web workbench + API
MODEL_DIR=artifacts/exported uv run uvicorn coverslip.api.app:app --reload
```

Open **<http://127.0.0.1:8000>** (interactive OpenAPI docs at `/docs`).

### 2. Run with Docker

```bash
# Lightweight serving image (ONNX Runtime + FastAPI + SQL, no PyTorch)
docker build -t coverslip .
docker run -p 8000:8000 coverslip

# Or run app + PostgreSQL 16 together
docker compose up --build
```

### 3. Use from Python

```python
from pathlib import Path
from coverslip.apps.cell_seg.plugin import CellSegPlugin

plugin = CellSegPlugin("artifacts/exported/resnet34_unet.onnx", runtime="onnxruntime")
plugin.load()

image_bytes = Path("assets/samples/bbbc038_fluorescence_test.png").read_bytes()
result = plugin.predict(
    image_bytes,
    mask_threshold=0.50,
    peak_threshold=0.35,
    min_cell_area=16,
)

print(f"Detected {result.summary['cell_count']} cells in {result.timings_ms['total']} ms")
print(f"Mean area: {result.summary['mean_area_px']:.1f} px")
# result.summary["cells"] -> per-cell area, centroid, circularity, bbox, confidence
# result.overlays -> base64 PNGs (mask, instance contours + IDs, uncertainty heatmap)
```

### 4. Call the REST API

```bash
curl -X POST http://127.0.0.1:8000/api/v1/predict \
  -F "file=@assets/samples/bbbc038_fluorescence_test.png" \
  -F "model_id=cell-nuclei:resnet34-onnx-v1" \
  -F "mask_threshold=0.50" \
  -F "peak_threshold=0.35" \
  -F "min_cell_area=16"
```

Key endpoints: `GET /healthz`, `GET /readyz`, `GET /api/v1/models`, `GET /api/v1/samples`, `POST /api/v1/predict`, `POST /api/v1/feedback`, `GET /api/v1/analytics/summary`.

## Architecture

Coverslip decouples **clients** from the **serving platform**, and decouples the **shared platform** from **task-specific model apps**:

```mermaid
flowchart LR
    subgraph Clients["Clients (decoupled over REST)"]
        WEB["Web UI (bundled)"]
        EXT["Python / CLI / Future Apps"]
    end

    subgraph Platform["Shared Platform (task-agnostic)"]
        API["Async FastAPI<br/>(/api/v1/*, /healthz, /readyz)"]
        POOL["ThreadPoolExecutor<br/>(non-blocking offload)"]
        REG["ModelRegistry<br/>(BaseModelPlugin)"]
        DB["SQLAlchemy + Raw SQL<br/>(SQLite / PostgreSQL)"]
    end

    subgraph Apps["Pluggable Apps (isolated)"]
        CELL["cell_seg<br/>(Active · ONNX / PyTorch)"]
        COIN["coin_count<br/>(Planned stub)"]
        EEG["eeg_cls<br/>(Planned stub)"]
        MORE["Your Custom App"]
    end

    WEB -->|"HTTP / JSON"| API
    EXT -->|"HTTP / JSON"| API
    API --> POOL
    POOL --> REG
    API --> DB
    REG --> CELL
    REG -.-> COIN
    REG -.-> EEG
    REG -.-> MORE
```

### Extending with a New App / Model

To add a new task without modifying the API routes or database schema:

1. Create a module under `src/coverslip/apps/<your_app>/`.
2. Implement `BaseModelPlugin` (`metadata`, `load()`, and a synchronous `predict()` returning `PredictionOutput` — the API layer handles threadpool offloading automatically).
3. Register the plugin with `ModelRegistry`:

```python
from coverslip.core import BaseModelPlugin, ModelMetadata, ModelRegistry, PredictionOutput

class MyAppPlugin(BaseModelPlugin):
    metadata = ModelMetadata(
        model_id="my-app:v1",
        task_type="custom",
        display_name="My Model",
        version="v1",
        runtime="onnxruntime",
        description="Custom model plugin.",
        input_size=(256, 256),
        classes=("background", "target"),
    )

    def load(self) -> None: ...
    def predict(self, raw_input: bytes, **options) -> PredictionOutput: ...

registry = ModelRegistry()
registry.register(MyAppPlugin())
```

Registered plugins are automatically exposed through `/api/v1/models`, `/api/v1/predict`, and the SQL telemetry pipeline.

## Features

- **Cell / nuclei analysis UI**: zero-build web workbench with 12 filterable sample images, drag-and-drop upload, live threshold sliders, 5 canvas views (original / instances / mask / uncertainty / side-by-side), sortable measurement table, and PNG/CSV export.
- **Pluggable model registry**: new tasks register via `BaseModelPlugin` + `ModelRegistry` without changing API or database code.
- **Lightweight async serving**: PyTorch models export to ONNX Runtime (no PyTorch in the production image); inference runs in a worker thread so the async API stays responsive.
- **Telemetry & feedback loop**: SQLite by default (switch to PostgreSQL via `DATABASE_URL`) with latency percentiles, confidence drift buckets, and human-corrected counting MAE.

## Benchmark Snapshot

Evaluated on the held-out **BBBC038v1** test split (`470 / 100 / 100` stratified split):

| Model | Params | Test Dice | Test IoU | Counting MAE |
|---|---:|---:|---:|---:|
| ScratchUNet | 1.95 M | 0.8925 | 0.8181 | 9.59 |
| ResNet34-UNet | 24.45 M | **0.9030** | **0.8299** | **8.40** |

Full commands, per-modality breakdowns, latency numbers, and limitations are in [`docs/training_benchmark.md`](docs/training_benchmark.md).

## Project Layout

```text
src/coverslip/
├── core/               # ModelRegistry, BaseModelPlugin, device/seed helpers
├── api/                # FastAPI routes, schemas, async lifespan
├── db/                 # SQLAlchemy models, async session, SQL analytics
└── apps/
    ├── cell_seg/       # Active: data, U-Net models, train/eval/export, plugin
    ├── coin_count/     # Planned stub
    └── eeg_cls/        # Planned stub
web/                    # Zero-build frontend & SVG favicon
assets/                 # Bundled samples, logo, UI screenshot
scripts/                # SHA256-verified ONNX model downloader
docs/                   # Training & evaluation benchmark report
```

## Training & Development

```bash
uv sync --frozen --group dev
uv run ruff check src tests
uv run pytest -v

# Prepare data, train, evaluate, and export ONNX
uv run python -m coverslip.apps.cell_seg.data.prepare bbbc038 --output-dir data/processed/bbbc038
uv run python -m coverslip.apps.cell_seg.train --manifest data/processed/bbbc038/manifest.csv --output-dir artifacts/resnet_bbbc038 --model resnet_unet --epochs 20
uv run python -m coverslip.apps.cell_seg.evaluate --checkpoint artifacts/resnet_bbbc038/best.pt --output-dir artifacts/eval_resnet_test --split test
uv run python -m coverslip.apps.cell_seg.export --checkpoint artifacts/resnet_bbbc038/best.pt --output artifacts/exported/resnet34_unet.onnx --model-id cell-nuclei:resnet34-onnx-v1
```

## Roadmap

- `apps/coin_count/` — tabletop coin segmentation & counting stub (`NotImplementedError`).
- `apps/eeg_cls/` — 2D EEG/biosignal spectrogram classification stub (`NotImplementedError`).
- External hold-out dataset evaluation, batch inference, and automated drift alerts.

## License & Acknowledgments

- **Code**: [MIT License](LICENSE)
- **Dataset**: **BBBC038v1** (Broad Bioimage Benchmark Collection, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/))
- **Pretrained Backbone**: `torchvision` ResNet34 weights (BSD-3-Clause)
