"""Task-routed encoder of CylVis.

The surface grid (9 height bins x 12 azimuth sectors x 16 descriptors) is
embedded once and then routed to two branches:

* a global branch (two-layer Transformer over all 108 cells) for the segment
  output, and
* a spatial branch (axial attention, first across the 12 sectors of each
  height bin, then across the 9 height bins of each sector) for the slice and
  cell outputs.

``attention_mode="hybrid"`` is the model reported in the paper; ``"axial"`` and
``"full"`` are the single-branch variants used in the ablation.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .representation import SURFACE_TOKEN_FEATURE_NAMES

META_FEATURES = (
    "station_count",
    "log_point_count",
    "height_span_m",
    "occupied_height_fraction",
    "scanner_sector_fraction",
    "max_scanner_angle_gap_deg",
    "scanner_entropy",
    "mean_scanner_distance_m",
)


def _attention_layer(token_dim):
    return nn.TransformerEncoderLayer(
        d_model=token_dim,
        nhead=4,
        dim_feedforward=token_dim * 2,
        dropout=0.12,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )


class PredictionHead(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        hidden = max(64, min(192, input_dim // 2))
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden, 64),
            nn.GELU(),
            nn.Linear(64, output_dim),
        )

    def forward(self, features):
        return self.network(features)


class CylVis(nn.Module):
    """Segment, slice and surface-cell outputs from a 9 x 12 surface grid.

    Outputs of ``forward``:

    * ``global``  [B, 5]: segment failure logit, radius MAE (cm-scale, >= 0) and
      its log variance, centre MAE (>= 0) and its log variance;
    * ``slice``   [B, 9, 3]: slice failure logit, radius error, centre error;
    * ``cell_missing`` [B, 9, 12]: missing logit of every surface cell.
    """

    def __init__(
        self,
        height_bins=9,
        azimuth_bins=12,
        token_dim=96,
        use_meta=True,
        attention_mode="hybrid",
        token_features=len(SURFACE_TOKEN_FEATURE_NAMES),
    ):
        super().__init__()
        if attention_mode not in ("axial", "full", "hybrid"):
            raise ValueError(f"Unsupported attention mode: {attention_mode}")
        self.height_bins = height_bins
        self.azimuth_bins = azimuth_bins
        self.use_meta = use_meta
        self.attention_mode = attention_mode
        angles = torch.arange(azimuth_bins, dtype=torch.float32) * (2.0 * math.pi / azimuth_bins)
        self.register_buffer("azimuth_fourier", torch.stack((torch.sin(angles), torch.cos(angles)), dim=1))

        self.token_projection = nn.Sequential(
            nn.Linear(token_features, token_dim), nn.LayerNorm(token_dim), nn.GELU()
        )
        self.height_position = nn.Parameter(torch.zeros(1, height_bins, 1, token_dim))
        nn.init.normal_(self.height_position, std=0.02)
        self.azimuth_projection = nn.Linear(2, token_dim, bias=False)
        self.empty_embedding = nn.Parameter(torch.zeros(1, 1, 1, token_dim))
        nn.init.normal_(self.empty_embedding, std=0.02)

        if attention_mode in ("axial", "hybrid"):
            self.azimuth_attention = nn.TransformerEncoder(_attention_layer(token_dim), num_layers=1)
            self.height_attention = nn.TransformerEncoder(_attention_layer(token_dim), num_layers=1)
        if attention_mode in ("full", "hybrid"):
            self.full_attention = nn.TransformerEncoder(_attention_layer(token_dim), num_layers=2)
        if attention_mode == "hybrid":
            self.global_norm = nn.LayerNorm(token_dim)
            self.local_norm = nn.LayerNorm(token_dim)
        else:
            self.final_norm = nn.LayerNorm(token_dim)

        meta_dim = len(META_FEATURES) if use_meta else 0
        global_dim = token_dim * 3 + height_bins + azimuth_bins + meta_dim
        self.global_head = PredictionHead(global_dim, 5)
        self.slice_head = PredictionHead(token_dim * 2, 3)
        self.cell_missing_head = nn.Linear(token_dim, 1)

    def forward(self, tokens, meta=None):
        batch = tokens.shape[0]
        occupied = tokens[:, :, :, 3]
        encoded = (
            self.token_projection(tokens)
            + self.height_position
            + self.azimuth_projection(self.azimuth_fourier).view(1, 1, self.azimuth_bins, -1)
            + (occupied <= 0).unsqueeze(-1) * self.empty_embedding
        )

        axial = full = None
        if self.attention_mode in ("axial", "hybrid"):
            seq = self.azimuth_attention(encoded.reshape(batch * self.height_bins, self.azimuth_bins, -1))
            axial = seq.reshape(batch, self.height_bins, self.azimuth_bins, -1)
            seq = axial.permute(0, 2, 1, 3).reshape(batch * self.azimuth_bins, self.height_bins, -1)
            axial = self.height_attention(seq).reshape(batch, self.azimuth_bins, self.height_bins, -1).permute(0, 2, 1, 3)
        if self.attention_mode in ("full", "hybrid"):
            seq = encoded.reshape(batch, self.height_bins * self.azimuth_bins, -1)
            full = self.full_attention(seq).reshape(batch, self.height_bins, self.azimuth_bins, -1)

        if self.attention_mode == "hybrid":
            global_encoded, local_encoded = self.global_norm(full), self.local_norm(axial)
        else:
            global_encoded = local_encoded = self.final_norm(axial if self.attention_mode == "axial" else full)

        flat = global_encoded.reshape(batch, self.height_bins * self.azimuth_bins, -1)
        weights = occupied.reshape(batch, -1).unsqueeze(-1)
        combined = [
            flat.mean(dim=1),
            flat.max(dim=1).values,
            (flat * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0),
            occupied.mean(dim=2),
            occupied.mean(dim=1),
        ]
        if self.use_meta:
            if meta is None:
                raise ValueError("This model was built with use_meta=True; pass the 8 standardized metadata values.")
            combined.append(meta)
        raw = self.global_head(torch.cat(combined, dim=1))
        global_output = torch.stack(
            (raw[:, 0], F.softplus(raw[:, 1]), raw[:, 2], F.softplus(raw[:, 3]), raw[:, 4]), dim=1
        )
        slice_raw = self.slice_head(torch.cat((local_encoded.mean(dim=2), local_encoded.max(dim=2).values), dim=2))
        slice_output = torch.stack(
            (slice_raw[:, :, 0], F.softplus(slice_raw[:, :, 1]), F.softplus(slice_raw[:, :, 2])), dim=2
        )
        return {
            "global": global_output,
            "slice": slice_output,
            "cell_missing": self.cell_missing_head(local_encoded).squeeze(-1),
        }
