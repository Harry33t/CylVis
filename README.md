# CylVis

**Pre-reconstruction scan sufficiency and gap localization for tropical tree stems from partial TLS**

**Interactive demo: https://harry33t.github.io/CylVis/**

![CylVis workflow](docs/workflow.png)

From the partial point cloud of the terrestrial laser scanning (TLS) stations scanned so far, CylVis predicts three things for the 1.5–6.0 m lower stem before any reconstruction:

- **segment**: whether the scan is sufficient for a reliable stem reconstruction;
- **slices**: which 0.5 m slices will fail a circle fit;
- **surface cells**: where on the stem surface the points are missing, on a grid of 9 height bins × 12 azimuth sectors.

## What is in this repository

| Path | Content |
|---|---|
| `cylvis/representation.py` | Surface-aligned grid: per-slice circle fit, surface azimuth, 16 descriptors per cell |
| `cylvis/model.py` | Task-routed encoder (global Transformer branch + axial-attention branch), 388,777 parameters |
| `examples/demo.py` | Builds the grid for a synthetic two-station stem and runs a forward pass |
| `docs/` | Source of the interactive demo page |

Training scripts, label generation and model weights are not included.

## Usage

```bash
pip install -r requirements.txt
python examples/demo.py
```

`build_surface_visibility_tokens(xyz, height, view_azimuth_deg, view_distance_m, station_ids)` takes the partial stem points in plot coordinates, their height above ground, the azimuth and horizontal distance of the station that recorded each point, and the station ids. It returns a `(9, 12, 16)` array. Azimuth sectors are measured counterclockwise from the x-axis of the plot coordinates.

`CylVis(attention_mode="hybrid", use_meta=True)` maps a batch of grids and 8 standardized acquisition metadata values (`cylvis.model.META_FEATURES`) to segment, slice and cell logits.

## Data

The demo uses tree 080_T7 of plot FG6c2 from the ForestScan dataset (Chavana-Bryant et al., 2026, *Earth System Science Data* 18, 1243–1274). Predictions come from a model trained on plot FG5c1 only.

## Citation

A citation will be added when the paper is published.
