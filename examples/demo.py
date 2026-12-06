"""Build the surface grid for a synthetic two-station stem and run CylVis.

The weights are random, so the printed probabilities carry no meaning; the
script only shows the expected inputs and output shapes.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cylvis import CylVis, build_surface_visibility_tokens  # noqa: E402

rng = np.random.default_rng(0)
points, heights, azimuths, distances, stations = [], [], [], [], []
for station, scanner_az in ((0, 0.0), (1, 120.0)):
    # each station sees roughly the half of the stem surface that faces it
    theta = np.deg2rad(scanner_az + rng.uniform(-80, 80, 3000))
    z = rng.uniform(1.5, 6.0, 3000)
    radius = 0.08 - 0.004 * (z - 1.5)
    xyz = np.c_[radius * np.cos(theta), radius * np.sin(theta), z] + rng.normal(0, 0.003, (3000, 3))
    points.append(xyz)
    heights.append(z)
    azimuths.append(np.full(3000, scanner_az))
    distances.append(np.full(3000, 8.0))
    stations.append(np.full(3000, station))

tokens = build_surface_visibility_tokens(
    np.concatenate(points), np.concatenate(heights), np.concatenate(azimuths),
    np.concatenate(distances), np.concatenate(stations),
)
print("surface grid:", tokens.shape)  # (9, 12, 16)

model = CylVis(attention_mode="hybrid", use_meta=True).eval()
print("trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
meta = torch.zeros(1, 8)  # standardized acquisition metadata, see cylvis.model.META_FEATURES
with torch.no_grad():
    out = model(torch.from_numpy(tokens)[None], meta)
print("segment failure probability:", torch.sigmoid(out["global"][:, 0]).item())
print("slice failure probabilities:", torch.sigmoid(out["slice"][0, :, 0]).numpy().round(2))
print("cell missing probabilities:", tuple(torch.sigmoid(out["cell_missing"]).shape))
