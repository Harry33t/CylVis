"""Surface-aligned representation of CylVis.

A circle is fitted to the partial points of every 0.5 m height bin (Kasa fit,
with a whole-segment fallback for bins with fewer than 30 points). Each point
gets the azimuth of its own surface position around that centre, measured
counterclockwise from the x-axis of the plot coordinates, and is assigned to
one of 9 height bins x 12 azimuth sectors. Every cell carries 16 descriptors
computed from the partial points and the registered scanner positions only.
"""

import math

import numpy as np

TOKEN_FEATURE_NAMES = (
    "log_count_fraction",
    "global_point_fraction",
    "within_height_fraction",
    "occupied",
    "fine_height_coverage",
    "vertical_span_fraction",
    "mean_scanner_distance",
    "scanner_distance_std",
    "view_aligned_depth_std",
    "view_cross_range_std",
    "station_diversity",
    "view_direction_concentration",
)


def _safe_resultant(angles):
    if len(angles) == 0:
        return 0.0
    return float(np.hypot(np.cos(angles).mean(), np.sin(angles).mean()))

SURFACE_EXTRA_FEATURE_NAMES = (
    "line_of_sight",
    "facing_weighted_count",
    "neighbour_occupancy",
    "visible_station_share",
)
SURFACE_TOKEN_FEATURE_NAMES = TOKEN_FEATURE_NAMES + SURFACE_EXTRA_FEATURE_NAMES


def fit_circle(xy):
    """Kasa algebraic circle fit; returns (cx, cy, r)."""
    x = xy[:, 0]
    y = xy[:, 1]
    design = np.c_[2.0 * x, 2.0 * y, np.ones(len(x))]
    solution = np.linalg.lstsq(design, x * x + y * y, rcond=None)[0]
    radius = math.sqrt(max(solution[2] + solution[0] ** 2 + solution[1] ** 2, 1e-6))
    return float(solution[0]), float(solution[1]), float(radius)


def _robust_fits(xyz, height_index, height_bins):
    """Per-height-bin circle fit with a global fallback for sparse bins."""
    try:
        global_fit = fit_circle(xyz[:, :2])
    except np.linalg.LinAlgError:
        global_fit = (float(np.median(xyz[:, 0])), float(np.median(xyz[:, 1])), 0.2)
    if not 0.03 < global_fit[2] < 1.5:
        global_fit = (float(np.median(xyz[:, 0])), float(np.median(xyz[:, 1])), 0.2)
    fits = np.zeros((height_bins, 3), dtype=np.float64)
    for index in range(height_bins):
        mask = height_index == index
        if mask.sum() >= 30:
            try:
                candidate = fit_circle(xyz[mask, :2])
            except np.linalg.LinAlgError:
                candidate = global_fit
        else:
            candidate = global_fit
        if not 0.03 < candidate[2] < 1.5:
            candidate = global_fit
        fits[index] = candidate
    return fits


def build_surface_visibility_tokens(
    xyz,
    height,
    view_azimuth_deg,
    view_distance_m,
    station_ids,
    height_bins=9,
    azimuth_bins=12,
    min_height=1.5,
    max_height=6.0,
    rotation_bins=0,
):
    """Return ``[height_bins, azimuth_bins, 16]`` surface-indexed tokens.

    ``rotation_bins`` rotates the grid by whole sectors; it is used only for
    training augmentation and is 0 at inference.
    """

    xyz = np.asarray(xyz, dtype=np.float32)
    height = np.asarray(height, dtype=np.float32).reshape(-1)
    view_azimuth = np.deg2rad(np.asarray(view_azimuth_deg, dtype=np.float32).reshape(-1))
    distance = np.asarray(view_distance_m, dtype=np.float32).reshape(-1)
    station_ids = np.asarray(station_ids).reshape(-1)
    if not (len(xyz) == len(height) == len(view_azimuth) == len(distance) == len(station_ids)):
        raise ValueError("Point-level visibility arrays have different lengths")

    two_pi = 2.0 * math.pi
    bin_width = two_pi / azimuth_bins
    rotation_bins = int(rotation_bins) % azimuth_bins
    rotation = rotation_bins * bin_width
    tokens = np.zeros((height_bins, azimuth_bins, len(SURFACE_TOKEN_FEATURE_NAMES)), dtype=np.float32)

    finite = (
        np.isfinite(xyz).all(axis=1)
        & np.isfinite(height)
        & np.isfinite(view_azimuth)
        & np.isfinite(distance)
    )
    roi = finite & (height >= min_height) & (height < max_height)
    if not roi.any():
        return tokens
    xyz = xyz[roi]
    height = height[roi]
    view_azimuth = view_azimuth[roi]
    distance = distance[roi]
    station_ids = station_ids[roi]

    height_width = (max_height - min_height) / float(height_bins)
    height_index = np.clip(
        np.floor((height - min_height) / height_width).astype(np.int64), 0, height_bins - 1
    )
    fits = _robust_fits(xyz, height_index, height_bins)

    # Surface azimuth of every point around its own height bin's fitted axis.
    centre = fits[height_index]
    surface_azimuth = np.remainder(
        np.arctan2(xyz[:, 1] - centre[:, 1], xyz[:, 0] - centre[:, 0]) + rotation, two_pi
    )
    azimuth_index = np.clip(
        np.floor(surface_azimuth / two_pi * azimuth_bins).astype(np.int64), 0, azimuth_bins - 1
    )

    total = max(len(xyz), 1)
    total_log = max(math.log1p(total), 1.0)
    stations = np.unique(station_ids)
    global_station_count = max(len(stations), 1)
    height_counts = np.bincount(height_index, minlength=height_bins).astype(np.float32)
    relative_xy = xyz[:, :2] - centre[:, :2]

    # Physics channels: geometry of each station relative to every surface sector.
    sector_centres = (np.arange(azimuth_bins) + 0.5) * bin_width
    line_of_sight = np.full((height_bins, azimuth_bins), math.pi, dtype=np.float64)
    facing_count = np.zeros((height_bins, azimuth_bins), dtype=np.float64)
    present = np.zeros((height_bins, azimuth_bins), dtype=np.float64)
    for station in stations:
        station_mask = station_ids == station
        # A station observes a sector from its own direction; the sector is facing
        # the station when the surface normal points back towards it.
        station_angle = np.remainder(np.median(view_azimuth[station_mask]) + rotation, two_pi)
        offset = np.abs(np.remainder(sector_centres - station_angle + math.pi, two_pi) - math.pi)
        counts = np.bincount(height_index[station_mask], minlength=height_bins).astype(np.float64)
        visible = counts > 0
        line_of_sight = np.where(
            visible[:, None], np.minimum(line_of_sight, offset[None, :]), line_of_sight
        )
        facing_count += counts[:, None] * np.cos(np.minimum(offset, math.pi / 2.0))[None, :]
        present += visible[:, None].astype(np.float64)

    occupancy = np.zeros((height_bins, azimuth_bins), dtype=np.float64)
    np.add.at(occupancy, (height_index, azimuth_index), 1.0)
    neighbour = np.roll(occupancy, 1, axis=1) + np.roll(occupancy, -1, axis=1)

    for height_bin in range(height_bins):
        for azimuth_bin in range(azimuth_bins):
            mask = (height_index == height_bin) & (azimuth_index == azimuth_bin)
            count = int(mask.sum())
            physics = (
                line_of_sight[height_bin, azimuth_bin] / math.pi,
                math.log1p(facing_count[height_bin, azimuth_bin]) / 8.0,
                math.log1p(neighbour[height_bin, azimuth_bin]) / 8.0,
                present[height_bin, azimuth_bin] / float(global_station_count),
            )
            if count == 0:
                tokens[height_bin, azimuth_bin, len(TOKEN_FEATURE_NAMES):] = physics
                continue
            local_height = height[mask]
            local_view = view_azimuth[mask]
            local_distance = distance[mask]
            local_relative = relative_xy[mask]
            view_x = np.cos(local_view)
            view_y = np.sin(local_view)
            along = local_relative[:, 0] * view_x + local_relative[:, 1] * view_y
            cross = -local_relative[:, 0] * view_y + local_relative[:, 1] * view_x
            local_start = min_height + height_bin * height_width
            fine_index = np.floor(
                np.clip((local_height - local_start) / height_width, 0.0, 0.9999) * 5.0
            ).astype(np.int64)
            tokens[height_bin, azimuth_bin] = np.asarray(
                (
                    math.log1p(count) / total_log,
                    count / float(total),
                    count / float(max(height_counts[height_bin], 1.0)),
                    1.0,
                    len(np.unique(fine_index)) / 5.0,
                    min(1.0, (float(local_height.max()) - float(local_height.min())) / height_width),
                    np.clip(float(local_distance.mean()) / 25.0, 0.0, 2.0),
                    np.clip(float(local_distance.std()) / 10.0, 0.0, 2.0),
                    np.clip(float(along.std()) / 0.25, 0.0, 4.0),
                    np.clip(float(cross.std()) / 0.25, 0.0, 4.0),
                    len(np.unique(station_ids[mask])) / float(global_station_count),
                    _safe_resultant(local_view),
                )
                + physics,
                dtype=np.float32,
            )
    return tokens
