#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from scipy.signal import find_peaks
import contextily


# -----------------------------
# Data structures
# -----------------------------

@dataclass
class LapData:
    lap_id: int
    df: pd.DataFrame
    lap_time_s: float
    total_distance_m: float
    source_name: str  # filename for legend labeling


# -----------------------------
# Column detection helpers
# -----------------------------

TIME_CANDIDATES = [
    "elapsed_time",
    "elapsed time",
    "session time",
    "time",
    "timestamp",
    "date",
    "datetime",
]

SPEED_CANDIDATES = [
    "speed",
    "gps speed",
    "velocity",
    "speed (km/h)",
    "speed km/h",
    "speed_mph",
    "speed (mph)",
    "speed mph",
    "speed (m/s)",
    "speed m/s",
]

LAP_CANDIDATES = [
    "lap",
    "lap #",
    "lap_number",
    "lap number",
    "current lap",
]

DISTANCE_CANDIDATES = [
    "distance",
    "distance traveled",
    "distance_traveled",
    "distance (m)",
    "distance m",
]

LAT_CANDIDATES = [
    "latitude",
    "lat",
]

LON_CANDIDATES = [
    "longitude",
    "lon",
    "lng",
]

LATERAL_ACC_CANDIDATES = [
    "lateral_acc",
    "lateral acc",
    "lateral g",
    "lateral acceleration",
    "lat_acc",
    "lat g",
]

LONGITUDINAL_ACC_CANDIDATES = [
    "longitudinal_acc",
    "longitudinal acc",
    "longitudinal g",
    "longitudinal acceleration",
    "long_acc",
    "long g",
]


def normalize_name(name: str) -> str:
    return " ".join(str(name).strip().lower().replace("_", " ").split())


def find_column(columns: List[str], candidates: List[str]) -> Optional[str]:
    normalized_map = {normalize_name(c): c for c in columns}
    for candidate in candidates:
        if candidate in normalized_map:
            return normalized_map[candidate]

    for col in columns:
        ncol = normalize_name(col)
        for candidate in candidates:
            if candidate in ncol:
                return col
    return None


# -----------------------------
# Parsing helpers
# -----------------------------

def parse_time_column(series: pd.Series, source_name: str = "") -> pd.Series:
    s = series.copy()

    numeric_try = pd.to_numeric(s, errors="coerce")
    if numeric_try.notna().sum() > 0:
        values = numeric_try.astype(float)

        name = normalize_name(source_name)

        # If RaceChrono gives us elapsed/session time, it is already in seconds.
        if "elapsed" in name or "session" in name:
            return values - values.iloc[0]

        # If the column is explicitly a timestamp, assume unix seconds unless values are huge.
        if "timestamp" in name or "unix" in name:
            median_abs = np.nanmedian(np.abs(values.dropna().to_numpy()))
            if median_abs > 1e14:
                return (values - values.iloc[0]) / 1e9   # nanoseconds
            if median_abs > 1e11:
                return (values - values.iloc[0]) / 1e6   # microseconds
            if median_abs > 1e10:
                return (values - values.iloc[0]) / 1e3   # milliseconds
            return values - values.iloc[0]               # seconds

        # Generic numeric fallback:
        # if values look like ordinary telemetry time, keep as seconds
        return values - values.iloc[0]

    dt = pd.to_datetime(s, errors="coerce")
    if dt.notna().sum() > 0:
        elapsed = (dt - dt.iloc[0]).dt.total_seconds()
        return pd.to_numeric(elapsed, errors="coerce")

    raise ValueError("Could not parse time column as numeric or datetime.")


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise ValueError("CSV is empty.")

    time_col = find_column(df.columns.tolist(), TIME_CANDIDATES)
    speed_col = find_column(df.columns.tolist(), SPEED_CANDIDATES)
    lap_col = find_column(df.columns.tolist(), LAP_CANDIDATES)
    distance_col = find_column(df.columns.tolist(), DISTANCE_CANDIDATES)
    lat_col = find_column(df.columns.tolist(), LAT_CANDIDATES)
    lon_col = find_column(df.columns.tolist(), LON_CANDIDATES)
    lateral_acc_col = find_column(df.columns.tolist(), LATERAL_ACC_CANDIDATES)
    longitudinal_acc_col = find_column(df.columns.tolist(), LONGITUDINAL_ACC_CANDIDATES)

    if time_col is None:
        raise ValueError(
            "Could not find a time column. Expected something like: time, timestamp, elapsed_time."
        )
    if speed_col is None:
        raise ValueError(
            "Could not find a speed column. Expected something like: speed, gps speed, speed (km/h), speed (mph)."
        )

    out = df.copy()

    # Force parsed time to numeric and drop bad rows
    out["elapsed_s"] = pd.to_numeric(parse_time_column(out[time_col], time_col), errors="coerce")
    out = out.dropna(subset=["elapsed_s"]).copy()
    out = out.sort_values("elapsed_s").reset_index(drop=True)

    speed_mps, inferred_unit = convert_speed_to_mps(out[speed_col], speed_col)
    out["speed_mps"] = pd.to_numeric(speed_mps, errors="coerce")
    out["speed_kph"] = out["speed_mps"] * 3.6
    out["speed_mph"] = out["speed_mps"] / 0.44704

    dt = out["elapsed_s"].diff()
    dt = pd.to_numeric(dt, errors="coerce").fillna(0.0).clip(lower=0.0)
    out["dt_s"] = dt

    if distance_col is not None:
        dist = pd.to_numeric(out[distance_col], errors="coerce").astype(float)
        if dist.notna().sum() > 3:
            first_idx = dist.first_valid_index()
            d0 = dist.loc[first_idx] if first_idx is not None else 0.0
            out["distance_m"] = (dist - d0).interpolate(limit_direction="both")
        else:
            out["distance_m"] = (out["speed_mps"] * out["dt_s"]).cumsum()
    else:
        out["distance_m"] = (out["speed_mps"] * out["dt_s"]).cumsum()

    if lap_col is not None:
        lap_values = pd.to_numeric(out[lap_col], errors="coerce")
        if lap_values.notna().sum() > 0:
            out["lap_id"] = lap_values.ffill().bfill().astype(int)
        else:
            out["lap_id"] = 1
    else:
        out["lap_id"] = 1

    if lat_col is not None and lon_col is not None:
        out["latitude"] = pd.to_numeric(out[lat_col], errors="coerce")
        out["longitude"] = pd.to_numeric(out[lon_col], errors="coerce")
    else:
        out["latitude"] = np.nan
        out["longitude"] = np.nan

    # Both channels are reported by RaceChrono in g already, so no unit conversion is needed.
    out["lateral_g"] = pd.to_numeric(out[lateral_acc_col], errors="coerce") if lateral_acc_col is not None else np.nan
    out["longitudinal_g"] = (
        pd.to_numeric(out[longitudinal_acc_col], errors="coerce") if longitudinal_acc_col is not None else np.nan
    )

    out.attrs["time_col"] = time_col
    out.attrs["speed_col"] = speed_col
    out.attrs["speed_unit_inferred"] = inferred_unit
    out.attrs["lap_col"] = lap_col
    out.attrs["distance_col"] = distance_col
    out.attrs["lat_col"] = lat_col
    out.attrs["lon_col"] = lon_col
    out.attrs["lateral_acc_col"] = lateral_acc_col
    out.attrs["longitudinal_acc_col"] = longitudinal_acc_col
    return out


def split_laps(df: pd.DataFrame) -> List[LapData]:
    laps: List[LapData] = []

    for lap_id, lap_df in df.groupby("lap_id"):
        lap_df = lap_df.copy().reset_index(drop=True)
        if len(lap_df) < 2:
            continue

        lap_df["lap_elapsed_s"] = lap_df["elapsed_s"] - lap_df["elapsed_s"].iloc[0]
        lap_df["lap_distance_m"] = lap_df["distance_m"] - lap_df["distance_m"].iloc[0]

        lap_time_s = float(lap_df["lap_elapsed_s"].iloc[-1])
        total_distance_m = float(lap_df["lap_distance_m"].iloc[-1])

        if lap_time_s <= 0 or total_distance_m <= 0:
            continue

        laps.append(
            LapData(
                lap_id=int(lap_id),
                df=lap_df,
                lap_time_s=lap_time_s,
                total_distance_m=total_distance_m,
                source_name=f"Lap {int(lap_id)}",
            )
        )

    if not laps:
        raise ValueError("No valid laps found after parsing.")
    return laps


def choose_reference_lap(laps: List[LapData], reference: str) -> LapData:
    if reference == "fastest":
        return min(laps, key=lambda lap: lap.lap_time_s)

    try:
        lap_id = int(reference)
    except ValueError as exc:
        raise ValueError("Reference must be 'fastest' or a lap number like 2.") from exc

    for lap in laps:
        if lap.lap_id == lap_id:
            return lap
    raise ValueError(f"Requested reference lap {lap_id} was not found.")


# -----------------------------
# Track grouping
# -----------------------------
#
# Laps from different physical tracks must never be compared against each
# other (build_comparison_table truncates to the shortest lap's distance,
# which silently produces a meaningless comparison if the "shortest lap" is
# actually a different, shorter track). Laps are grouped by GPS start
# location when available, since two different tracks are almost always far
# apart; lap total distance is used as a fallback for files with no GPS data.

GEO_GROUP_RADIUS_M = 3000.0
DISTANCE_GROUP_TOLERANCE = 0.15


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def lap_start_location(lap: LapData) -> Optional[Tuple[float, float]]:
    lat = lap.df["latitude"].to_numpy(dtype=float)
    lon = lap.df["longitude"].to_numpy(dtype=float)
    valid = ~np.isnan(lat) & ~np.isnan(lon)
    if not valid.any():
        return None
    idx = int(np.argmax(valid))
    return float(lat[idx]), float(lon[idx])


def group_laps_by_track(laps: List[LapData]) -> List[List[LapData]]:
    groups: List[List[LapData]] = []
    group_anchors: List[Tuple[Optional[Tuple[float, float]], float]] = []

    for lap in laps:
        loc = lap_start_location(lap)
        placed = False

        for group, (geo_anchor, dist_anchor) in zip(groups, group_anchors):
            if loc is not None and geo_anchor is not None:
                if haversine_distance_m(loc[0], loc[1], geo_anchor[0], geo_anchor[1]) <= GEO_GROUP_RADIUS_M:
                    group.append(lap)
                    placed = True
                    break
            elif loc is None and geo_anchor is None:
                if abs(lap.total_distance_m - dist_anchor) / dist_anchor <= DISTANCE_GROUP_TOLERANCE:
                    group.append(lap)
                    placed = True
                    break

        if not placed:
            groups.append([lap])
            group_anchors.append((loc, lap.total_distance_m))

    return groups


def interpolate_optional_channel(
    unique_dist: np.ndarray, unique_idx: np.ndarray, values: np.ndarray, distance_grid_m: np.ndarray
) -> np.ndarray:
    unique_values = values[unique_idx]
    if not np.any(~np.isnan(unique_values)):
        return np.full_like(distance_grid_m, np.nan, dtype=float)
    filled = pd.Series(unique_values).interpolate(limit_direction="both").to_numpy()
    return np.interp(distance_grid_m, unique_dist, filled)


def interpolate_lap_on_distance(lap: LapData, distance_grid_m: np.ndarray) -> pd.DataFrame:
    src = lap.df
    src_dist = src["lap_distance_m"].to_numpy(dtype=float)
    src_time = src["lap_elapsed_s"].to_numpy(dtype=float)
    src_speed_kph = src["speed_kph"].to_numpy(dtype=float)
    src_lateral_g = src["lateral_g"].to_numpy(dtype=float)
    src_longitudinal_g = src["longitudinal_g"].to_numpy(dtype=float)

    # Deduplicate distance values to keep np.interp happy.
    unique_dist, unique_idx = np.unique(src_dist, return_index=True)
    unique_time = src_time[unique_idx]
    unique_speed_kph = src_speed_kph[unique_idx]

    interp_time = np.interp(distance_grid_m, unique_dist, unique_time)
    interp_speed_kph = np.interp(distance_grid_m, unique_dist, unique_speed_kph)
    interp_lateral_g = interpolate_optional_channel(unique_dist, unique_idx, src_lateral_g, distance_grid_m)
    interp_longitudinal_g = interpolate_optional_channel(unique_dist, unique_idx, src_longitudinal_g, distance_grid_m)

    return pd.DataFrame(
        {
            "distance_m": distance_grid_m,
            "time_s": interp_time,
            "speed_kph": interp_speed_kph,
            "lateral_g": interp_lateral_g,
            "longitudinal_g": interp_longitudinal_g,
        }
    )


def build_comparison_table(laps: List[LapData], reference_lap: LapData, grid_step_m: float = 1.0) -> Dict[
    int, pd.DataFrame]:
    max_common_distance = min(lap.total_distance_m for lap in laps)
    if max_common_distance <= grid_step_m:
        raise ValueError("Not enough common lap distance to compare laps.")

    distance_grid = np.arange(0.0, max_common_distance, grid_step_m)
    ref_interp = interpolate_lap_on_distance(reference_lap, distance_grid)

    comparisons: Dict[int, pd.DataFrame] = {}
    comparisons[reference_lap.lap_id] = ref_interp.assign(delta_s=0.0)

    for lap in laps:
        if lap.lap_id == reference_lap.lap_id:
            continue
        lap_interp = interpolate_lap_on_distance(lap, distance_grid)
        lap_interp["delta_s"] = lap_interp["time_s"] - ref_interp["time_s"]
        comparisons[lap.lap_id] = lap_interp

    return comparisons


# -----------------------------
# Sector analysis
# -----------------------------

NUM_SECTORS = 4


def compute_sector_times(comparisons: Dict[int, pd.DataFrame], num_sectors: int = NUM_SECTORS) -> Dict[int, List[float]]:
    any_comp = next(iter(comparisons.values()))
    distance_grid = any_comp["distance_m"].to_numpy(dtype=float)
    boundaries = np.linspace(0.0, distance_grid[-1], num_sectors + 1)

    sector_times: Dict[int, List[float]] = {}
    for lap_id, comp in comparisons.items():
        dist = comp["distance_m"].to_numpy(dtype=float)
        time = comp["time_s"].to_numpy(dtype=float)
        boundary_times = np.interp(boundaries, dist, time)
        sector_times[lap_id] = list(np.diff(boundary_times))
    return sector_times


def print_sector_analysis(laps: List[LapData], comparisons: Dict[int, pd.DataFrame], num_sectors: int = NUM_SECTORS) -> None:
    sector_times = compute_sector_times(comparisons, num_sectors)
    lap_by_id = {lap.lap_id: lap for lap in laps}

    print(f"Sector analysis ({num_sectors} sectors):")
    header = "  " + "Lap".ljust(26) + "".join(f"S{i + 1}".rjust(9) for i in range(num_sectors))
    print(header)
    for lap_id, times in sector_times.items():
        lap = lap_by_id[lap_id]
        label = f"{lap.source_name} (Lap {lap.lap_id})"
        row = "  " + label.ljust(26) + "".join(f"{t:8.3f}s" for t in times)
        print(row)

    best_sectors = [min(times[i] for times in sector_times.values()) for i in range(num_sectors)]
    theoretical_best = sum(best_sectors)
    print()
    print("  Best sector times: " + ", ".join(f"S{i + 1}={t:.3f}s" for i, t in enumerate(best_sectors)))
    print(f"  Theoretical best lap: {format_lap_time(theoretical_best)}")


# -----------------------------
# Plotting
# -----------------------------

def format_lap_time(seconds: float) -> str:
    minutes = int(seconds // 60)
    secs = seconds - minutes * 60
    return f"{minutes}:{secs:06.3f}"


def latlon_to_web_mercator(lat: np.ndarray, lon: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    r = 6378137.0
    x = r * np.radians(lon)
    lat = np.clip(lat, -85.05112878, 85.05112878)
    y = r * np.log(np.tan(np.pi / 4.0 + np.radians(lat) / 2.0))
    return x, y


# -----------------------------
# Corner / straight speed markers
# -----------------------------
#
# A corner apex is a local minimum in the speed-vs-distance curve; the end of
# a straight is a local maximum. Markers are computed per lap and colored to
# match that lap's outline color on the map, so overlapping sessions stay
# distinguishable. Thresholds scale with track size/speed range so the same
# constants work for a tight karting track and a long road course.

CORNER_STRAIGHT_RESAMPLE_STEP_M = 3.0
CORNER_STRAIGHT_SMOOTH_WINDOW_SAMPLES = 5
CORNER_STRAIGHT_MIN_SEPARATION_FRACTION = 0.015
CORNER_STRAIGHT_MIN_SEPARATION_FLOOR_M = 15.0
CORNER_STRAIGHT_MIN_PROMINENCE_FRACTION = 0.06
CORNER_STRAIGHT_MIN_PROMINENCE_FLOOR_KPH = 3.0


@dataclass
class SpeedMarker:
    distance_m: float
    speed_kph: float
    latitude: float
    longitude: float


def resample_lap_for_markers(lap: LapData, step_m: float = CORNER_STRAIGHT_RESAMPLE_STEP_M) -> Optional[pd.DataFrame]:
    src = lap.df.dropna(subset=["latitude", "longitude", "speed_kph"])
    if len(src) < 2:
        return None

    src_dist = src["lap_distance_m"].to_numpy(dtype=float)
    unique_dist, unique_idx = np.unique(src_dist, return_index=True)
    if len(unique_dist) < 3:
        return None

    distance_grid = np.arange(unique_dist[0], unique_dist[-1], step_m)
    if len(distance_grid) < 3:
        return None

    speed = src["speed_kph"].to_numpy(dtype=float)[unique_idx]
    lat = src["latitude"].to_numpy(dtype=float)[unique_idx]
    lon = src["longitude"].to_numpy(dtype=float)[unique_idx]

    return pd.DataFrame(
        {
            "distance_m": distance_grid,
            "speed_kph": np.interp(distance_grid, unique_dist, speed),
            "latitude": np.interp(distance_grid, unique_dist, lat),
            "longitude": np.interp(distance_grid, unique_dist, lon),
        }
    )


def find_corner_and_straight_markers(lap: LapData) -> Tuple[List[SpeedMarker], List[SpeedMarker]]:
    resampled = resample_lap_for_markers(lap)
    if resampled is None:
        return [], []

    smoothed = (
        resampled["speed_kph"]
        .rolling(CORNER_STRAIGHT_SMOOTH_WINDOW_SAMPLES, center=True, min_periods=1)
        .mean()
        .to_numpy()
    )

    speed_range = float(np.nanmax(smoothed) - np.nanmin(smoothed))
    if speed_range <= 0:
        return [], []

    min_prominence = max(
        CORNER_STRAIGHT_MIN_PROMINENCE_FLOOR_KPH, speed_range * CORNER_STRAIGHT_MIN_PROMINENCE_FRACTION
    )
    min_separation_m = max(
        CORNER_STRAIGHT_MIN_SEPARATION_FLOOR_M, lap.total_distance_m * CORNER_STRAIGHT_MIN_SEPARATION_FRACTION
    )
    min_distance_samples = max(1, int(round(min_separation_m / CORNER_STRAIGHT_RESAMPLE_STEP_M)))

    peak_idx, peak_props = find_peaks(smoothed, prominence=min_prominence, distance=min_distance_samples)
    trough_idx, trough_props = find_peaks(-smoothed, prominence=min_prominence, distance=min_distance_samples)

    # Peaks and troughs are found independently above, so a peak and a trough
    # can still end up closer together than min_distance_samples (the
    # distance constraint only suppresses same-type neighbors). Merge both
    # and suppress the weaker (lower-prominence) side of any such pair, so
    # a single stretch of track never shows both a min and a max marker and
    # the icons never sit close enough to overlap.
    combined = [(int(i), "corner", float(p)) for i, p in zip(trough_idx, trough_props["prominences"])]
    combined += [(int(i), "straight", float(p)) for i, p in zip(peak_idx, peak_props["prominences"])]
    combined.sort(key=lambda item: item[0])

    kept: List[Tuple[int, str, float]] = []
    for item in combined:
        if kept and (item[0] - kept[-1][0]) < min_distance_samples:
            if item[2] > kept[-1][2]:
                kept[-1] = item
            continue
        kept.append(item)

    def to_marker(i: int) -> SpeedMarker:
        return SpeedMarker(
            distance_m=float(resampled["distance_m"].iloc[i]),
            speed_kph=float(resampled["speed_kph"].iloc[i]),
            latitude=float(resampled["latitude"].iloc[i]),
            longitude=float(resampled["longitude"].iloc[i]),
        )

    corner_markers = [to_marker(i) for i, kind, _ in kept if kind == "corner"]
    straight_markers = [to_marker(i) for i, kind, _ in kept if kind == "straight"]
    return corner_markers, straight_markers


def add_corner_and_straight_markers(ax, lap: LapData, color) -> bool:
    corner_markers, straight_markers = find_corner_and_straight_markers(lap)
    if not corner_markers and not straight_markers:
        return False

    for marker in corner_markers:
        x, y = latlon_to_web_mercator(np.array([marker.latitude]), np.array([marker.longitude]))
        ax.scatter(x, y, marker="v", facecolor=color, edgecolors="white", linewidths=1.0, s=70, zorder=6)
        ax.annotate(
            f"{marker.speed_kph:.0f}",
            (x[0], y[0]),
            textcoords="offset points",
            xytext=(0, -10),
            ha="center",
            va="top",
            fontsize=7,
            color="black",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=color, lw=1.2, alpha=0.9),
            zorder=7,
        )

    for marker in straight_markers:
        x, y = latlon_to_web_mercator(np.array([marker.latitude]), np.array([marker.longitude]))
        ax.scatter(x, y, marker="^", facecolor=color, edgecolors="white", linewidths=1.0, s=70, zorder=6)
        ax.annotate(
            f"{marker.speed_kph:.0f}",
            (x[0], y[0]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            va="bottom",
            fontsize=7,
            color="black",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=color, lw=1.2, alpha=0.9),
            zorder=7,
        )

    return True


def plot_track_map(laps: List[LapData], group_label: Optional[str] = None) -> None:
    valid_laps = []
    for lap in laps:
        lap_df = lap.df.dropna(subset=["latitude", "longitude", "speed_kph"]).copy()
        if len(lap_df) >= 2:
            valid_laps.append((lap, lap_df))

    if not valid_laps:
        print("Skipping satellite track map: no latitude/longitude data found.")
        return

    try:
        import contextily as cx
        from matplotlib.collections import LineCollection
        from matplotlib.lines import Line2D
    except ImportError:
        print("Skipping satellite track map: install dependencies with 'pip install contextily'")
        return

    fig, ax = plt.subplots(figsize=(11, 11), dpi=200)

    all_x = []
    all_y = []

    speed_cmap = plt.get_cmap("turbo")
    outline_colors = plt.cm.tab10(np.linspace(0, 1, max(len(valid_laps), 1)))

    legend_handles = []
    colorbar_mappable = None
    any_markers = False

    for idx, (lap, lap_df) in enumerate(valid_laps):
        lat = lap_df["latitude"].to_numpy(dtype=float)
        lon = lap_df["longitude"].to_numpy(dtype=float)
        speed = lap_df["speed_kph"].to_numpy(dtype=float)

        x, y = latlon_to_web_mercator(lat, lon)
        all_x.extend(x.tolist())
        all_y.extend(y.tolist())

        points = np.column_stack([x, y]).reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        segment_speed = 0.5 * (speed[:-1] + speed[1:])

        # 1) Thick black outline for contrast on satellite imagery
        # outline = LineCollection(
        #     segments,
        #     colors="black",
        #     linewidths=6,
        #     alpha=0.9,
        #     zorder=3,
        # )
        # ax.add_collection(outline)

        # 2) Thin driver-specific colored border so overlapping lines are distinguishable
        driver_outline = LineCollection(
            segments,
            colors=[outline_colors[idx]],
            linewidths=3,
            alpha=0.95,
            zorder=4,
        )
        ax.add_collection(driver_outline)

        # 3) Speed-colored line on top
        lc = LineCollection(
            segments,
            cmap=speed_cmap,
            linewidths=1.5,
            zorder=5,
        )
        lc.set_array(segment_speed)
        ax.add_collection(lc)

        colorbar_mappable = lc

        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=outline_colors[idx],
                lw=4,
                label=lap.source_name,
            )
        )

        if add_corner_and_straight_markers(ax, lap, outline_colors[idx]):
            any_markers = True

    xmin, xmax = min(all_x), max(all_x)
    ymin, ymax = min(all_y), max(all_y)
    xpad = max((xmax - xmin) * 0.08, 20.0)
    ypad = max((ymax - ymin) * 0.08, 20.0)

    ax.set_xlim(xmin - xpad, xmax + xpad)
    ax.set_ylim(ymin - ypad, ymax + ypad)

    cx.add_basemap(ax, source=cx.providers.Esri.WorldImagery, crs="EPSG:3857")

    if colorbar_mappable is not None:
        cbar = fig.colorbar(colorbar_mappable, ax=ax, shrink=0.8)
        cbar.set_label("Speed (km/h)")

    if any_markers:
        legend_handles.append(
            Line2D(
                [0], [0], marker="v", linestyle="None", markerfacecolor="dimgray", markeredgecolor="white",
                markersize=8, label="Corner min speed (color = lap)",
            )
        )
        legend_handles.append(
            Line2D(
                [0], [0], marker="^", linestyle="None", markerfacecolor="dimgray", markeredgecolor="white",
                markersize=8, label="Straight max speed (color = lap)",
            )
        )
    else:
        print("Skipping corner/straight speed markers: no laps had enough GPS/speed data.")

    ax.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        title="Drivers / Files",
    )

    title_suffix = f" [{group_label}]" if group_label else ""
    ax.set_title(f"Track Map with Speed-Colored Racing Line{title_suffix}")
    ax.set_axis_off()
    plt.tight_layout()


# Braking/accelerating zones are inferred from longitudinal G rather than a
# throttle/brake channel, since RaceChrono's phone-only GPS exports (the
# format used here) don't log OBD throttle/brake data.
BRAKE_ACCEL_G = -0.15
THROTTLE_ACCEL_G = 0.15


def find_contiguous_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    runs: List[Tuple[int, int]] = []
    start = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def add_accel_zone_shading(ax, reference_comp: pd.DataFrame) -> bool:
    distance = reference_comp["distance_m"].to_numpy(dtype=float)
    longitudinal_g = reference_comp["longitudinal_g"].to_numpy(dtype=float)

    if not np.any(~np.isnan(longitudinal_g)):
        return False

    for start, end in find_contiguous_runs(longitudinal_g < BRAKE_ACCEL_G):
        ax.axvspan(distance[start], distance[end], color="red", alpha=0.08, zorder=0)
    for start, end in find_contiguous_runs(longitudinal_g > THROTTLE_ACCEL_G):
        ax.axvspan(distance[start], distance[end], color="green", alpha=0.08, zorder=0)

    return True


def plot_gg_diagram(laps: List[LapData], group_label: Optional[str] = None) -> None:
    valid_laps = []
    for lap in laps:
        lap_df = lap.df.dropna(subset=["lateral_g", "longitudinal_g"])
        if len(lap_df) >= 2:
            valid_laps.append((lap, lap_df))

    if not valid_laps:
        print("Skipping g-g diagram: no lateral/longitudinal accelerometer data found.")
        return

    fig, ax = plt.subplots(figsize=(7, 7), dpi=200)
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(valid_laps), 1)))

    all_g_values = []
    for idx, (lap, lap_df) in enumerate(valid_laps):
        lateral_g = lap_df["lateral_g"].to_numpy(dtype=float)
        longitudinal_g = lap_df["longitudinal_g"].to_numpy(dtype=float)
        all_g_values.append(lateral_g)
        all_g_values.append(longitudinal_g)
        ax.scatter(lateral_g, longitudinal_g, s=4, alpha=0.5, color=colors[idx], label=lap.source_name)

    max_g = max(1.0, float(np.nanmax(np.abs(np.concatenate(all_g_values)))) * 1.1)
    ax.set_xlim(-max_g, max_g)
    ax.set_ylim(-max_g, max_g)
    ax.axhline(0.0, color="gray", linewidth=1, alpha=0.5)
    ax.axvline(0.0, color="gray", linewidth=1, alpha=0.5)
    ax.set_aspect("equal")

    title_suffix = f" [{group_label}]" if group_label else ""
    ax.set_title(f"G-G Diagram (Lateral vs Longitudinal G){title_suffix}")
    ax.set_xlabel("Lateral G")
    ax.set_ylabel("Longitudinal G (+ accel / - braking)")
    ax.grid(True, alpha=0.3)
    ax.legend(markerscale=3)
    plt.tight_layout()


def plot_results(
    laps: List[LapData],
    comparisons: Dict[int, pd.DataFrame],
    reference_lap: LapData,
    group_label: Optional[str] = None,
) -> None:
    title_suffix = f" [{group_label}]" if group_label else ""

    fig1, ax1 = plt.subplots(figsize=(11, 6), dpi=200)
    for lap in laps:
        comp = comparisons.get(lap.lap_id)
        if comp is None:
            continue
        ax1.plot(
            comp["distance_m"],
            comp["speed_kph"],
            linewidth=2,
            label=f"{lap.source_name} ({format_lap_time(lap.lap_time_s)})",
        )

    has_zones = add_accel_zone_shading(ax1, comparisons[reference_lap.lap_id])

    ax1.set_title(f"Speed vs Distance (Reference: {reference_lap.source_name}){title_suffix}")
    ax1.set_xlabel("Distance (m)")
    ax1.set_ylabel("Speed (km/h)")
    ax1.grid(True, alpha=0.3)

    handles, labels = ax1.get_legend_handles_labels()
    if has_zones:
        handles += [
            Patch(facecolor="green", alpha=0.3, label="Accel zone (reference lap)"),
            Patch(facecolor="red", alpha=0.3, label="Braking zone (reference lap)"),
        ]
        labels += ["Accel zone (reference lap)", "Braking zone (reference lap)"]
    ax1.legend(handles, labels)

    fig2, ax2 = plt.subplots(figsize=(11, 6), dpi=200)
    for lap in laps:
        comp = comparisons.get(lap.lap_id)
        if comp is None:
            continue
        ax2.plot(
            comp["distance_m"],
            comp["delta_s"],
            linewidth=2,
            label=f"{lap.source_name}",
        )

    ax2.axhline(0.0, linestyle="--", linewidth=1)
    ax2.set_title(f"Delta Time vs Distance (Reference: {reference_lap.source_name}){title_suffix}")
    ax2.set_xlabel("Distance (m)")
    ax2.set_ylabel("Delta Time")
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda y, _: format_seconds_delta(y)))
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plot_track_map(laps, group_label=group_label)
    plot_gg_diagram(laps, group_label=group_label)
    plt.tight_layout()


# -----------------------------
# Summary output
# -----------------------------

def print_summary(df: pd.DataFrame, laps: List[LapData], reference_lap: LapData) -> None:
    print("Detected columns:")
    print(f"  time     : {df.attrs.get('time_col')}")
    print(f"  speed    : {df.attrs.get('speed_col')} (inferred unit: {df.attrs.get('speed_unit_inferred')})")
    print(f"  lap      : {df.attrs.get('lap_col')}")
    print(f"  distance : {df.attrs.get('distance_col')}")
    print(f"  latitude : {df.attrs.get('lat_col')}")
    print(f"  longitude: {df.attrs.get('lon_col')}")
    print()

    print("Laps found:")
    for lap in laps:
        print(
            f"  Lap {lap.lap_id}: time={format_lap_time(lap.lap_time_s)}, "
            f"distance={lap.total_distance_m:.1f} m"
        )
    print()
    print(f"Reference lap: {reference_lap.lap_id} ({format_lap_time(reference_lap.lap_time_s)})")


# -----------------------------
# Main
# -----------------------------

def find_csv_files_in_script_directory() -> List[Path]:
    script_dir = Path(__file__).resolve().parent
    csv_files = sorted(script_dir.glob("*.csv"))
    if not csv_files:
        raise ValueError(
            f"No CSV files found in script directory: {script_dir}"
            "Put one or more CSV exports next to this script and run it again."
        )
    return csv_files


def load_csv(path):
    encodings = ["utf-8", "utf-8-sig", "latin1"]

    for encoding in encodings:
        try:
            text = path.read_text(encoding=encoding, errors="replace")
        except Exception:
            continue

        lines = text.splitlines()
        header_idx = None

        for i, line in enumerate(lines):
            l = line.lower()
            if "timestamp" in l and "fragment" in l:
                header_idx = i
                break

        if header_idx is None:
            continue

        skiprows = list(range(header_idx)) + [header_idx + 1, header_idx + 2]

        try:
            import pandas as pd
            df = pd.read_csv(path, encoding=encoding, skiprows=skiprows)
            df = df.dropna(how="all").reset_index(drop=True)
            return df
        except Exception:
            continue

    raise ValueError(
        f"Could not read CSV file: {path}\n"
        "The file was found, but the RaceChrono table could not be parsed."
    )


def convert_speed_to_mps(speed, source_name):
    import numpy as np
    import pandas as pd

    values = pd.to_numeric(speed, errors="coerce").astype(float)
    name = source_name.lower()

    if "mph" in name:
        return values * 0.44704, "mph"
    if "km/h" in name or "kmh" in name or "kph" in name:
        return values / 3.6, "km/h"
    if "m/s" in name:
        return values, "m/s"

    # fallback heuristic
    p95 = np.nanpercentile(values.dropna(), 95) if values.notna().any() else 0
    if p95 > 120:
        return values / 3.6, "km/h"
    if p95 > 70:
        return values * 0.44704, "mph"

    return values, "m/s"


def format_seconds_mmss(seconds: float) -> str:
    if pd.isna(seconds):
        return ""
    sign = "-" if seconds < 0 else ""
    seconds = abs(float(seconds))
    minutes = int(seconds // 60)
    secs = seconds - minutes * 60
    return f"{sign}{minutes:02d}:{secs:06.3f}"


def format_seconds_delta(seconds: float) -> str:
    if pd.isna(seconds):
        return ""
    sign = "-" if seconds < 0 else ""
    seconds = abs(float(seconds))
    return f"{sign}{seconds:.3f}s"


def main() -> None:
    grid_step_m = 1.0
    csv_files = find_csv_files_in_script_directory()

    all_laps: List[LapData] = []
    file_dfs: Dict[str, pd.DataFrame] = {}
    lap_offset = 0

    print("CSV files found:")
    for csv_file in csv_files:
        print(f"  - {csv_file.name}")
    print()

    for csv_file in csv_files:
        raw_df = load_csv(csv_file)
        df = preprocess_dataframe(raw_df)
        laps = split_laps(df)
        file_dfs[csv_file.name] = df

        # Make lap IDs unique across files.
        remapped_laps: List[LapData] = []
        for lap in laps:
            lap_df = lap.df.copy()
            new_lap_id = lap.lap_id + lap_offset
            lap_df["lap_id"] = new_lap_id
            remapped_laps.append(
                LapData(
                    lap_id=new_lap_id,
                    df=lap_df,
                    lap_time_s=lap.lap_time_s,
                    total_distance_m=lap.total_distance_m,
                    source_name=csv_file.name,
                )
            )

        lap_offset = max(lap.lap_id for lap in remapped_laps)
        all_laps.extend(remapped_laps)

    if not all_laps:
        raise ValueError("No valid laps were found in the CSV files next to the script.")

    track_groups = group_laps_by_track(all_laps)

    if len(track_groups) > 1:
        print(
            f"Detected {len(track_groups)} distinct tracks/sessions among the CSV files "
            "(grouped by GPS start location, falling back to lap distance) - "
            "comparing each group separately so laps from different tracks are never mixed.\n"
        )

    for group_idx, group_laps in enumerate(track_groups, start=1):
        group_label = f"Group {group_idx}" if len(track_groups) > 1 else None
        if group_label:
            print(f"=== {group_label} ===")
            for lap in group_laps:
                print(f"  {lap.source_name} - Lap {lap.lap_id}")

        reference_lap = choose_reference_lap(group_laps, "fastest")
        comparisons = build_comparison_table(group_laps, reference_lap, grid_step_m=grid_step_m)

        print_summary(file_dfs[group_laps[0].source_name], group_laps, reference_lap)
        print()
        print_sector_analysis(group_laps, comparisons)
        print()
        plot_results(group_laps, comparisons, reference_lap, group_label=group_label)

    plt.show()


if __name__ == "__main__":
    main()
