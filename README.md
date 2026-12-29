# ComfyUI NanoBanana Animation (`Luma Veil Preview`)

A minimal, GPU-friendly **ComfyUI** custom node that replaces raw noisy latent previews with a smooth **Luma Veil hexagonal chromatic dot-wave** animation while sampling, then reveals the **exact original full-resolution decoded PNG** directly inside the same node — including automatic mirroring onto **outer SubgraphNodes**.

## Features

- **Single minimal node (`Luma Veil Preview`)** — only `model` input and `model` output (no `vae`, `audio_vae`, or stacked widget clutter).
- **Idle-safe (zero background GPU usage)** — stays calm and static when no task is running; WebGL `requestAnimationFrame` only runs while sampling or revealing.
- **Exact full-resolution reveal** — suppresses noisy default `KSampler` previews and automatically catches the original output PNG from your workflow's `SaveImage` / `PreviewImage` node (`executed` event), revealing it with a luminance-driven Luma Veil wave.
- **Pure CSS fallback** — automatically falls back if WebGL is unavailable.
- **Built-in bottom save bar** — compact `filename prefix` input (saved with the workflow) and **`Save Image`** button that saves the original full-resolution PNG directly to ComfyUI's `output/` folder via a path-safe `/luma_veil/save_output` route.
- **Hover-only replay button (`↻`)** — replay the reveal transition on the finished image anytime.
- **Subgraph-ready & optimized** — automatically mirrors the preview and save bar onto outer ComfyUI **SubgraphNodes** (including nested subgraphs), running WebGL only on the currently visible graph view.

## Installation

1. Clone or copy this repository into your ComfyUI `custom_nodes` directory:
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/IGLXX/comfyui-nanobanana-animation.git
   ```
2. Restart ComfyUI.

## Usage

1. Add **`Luma Veil Preview`** (category: `LumaVeil/preview`).
2. Connect your loader's `MODEL` output into **`Luma Veil Preview`**, and connect its `MODEL` output into **`KSampler`**.
3. Keep a standard **`VAEDecode` -> `SaveImage` (or `PreviewImage`)** node in your workflow so **`Luma Veil Preview`** can reveal the exact full-resolution rendered output.
4. Optionally wrap **`KSampler`** + **`Luma Veil Preview`** into a **Subgraph** — the preview and bottom `filename prefix` + **`Save Image`** bar automatically appear on the outer SubgraphNode.

## Files

- `__init__.py` — Registers `LumaVeilPreviewOverride` and `WEB_DIRECTORY = "./web"`.
- `nodes.py` — Sampling wrapper, event emission for regular & subgraph nodes, default preview suppression, and `/luma_veil/save_output` endpoint.
- `web/luma_veil_preview.js` — WebGL Luma Veil shader, shared controller, subgraph mirroring, and bottom save bar.
- `web/luma_veil_preview.css` — Scoped UI styles and Pure CSS fallback animation.
- `Example Node/Example Node Workflow.json` — Ready-to-load example ComfyUI workflow.
