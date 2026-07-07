#!/usr/bin/env python3
"""
RaceChrono CSV lap comparison viewer

What this does:
- Reads a CSV exported from RaceChrono (or a similar logger)
- Splits the data into laps using a lap column if present
- Computes distance traveled from time + speed
- Compares each lap to a reference lap using distance-based alignment
- Displays:
    1) speed vs distance
    2) delta time vs distance

Why CSV:
- It is the easiest format to support robustly in Python
- RaceChrono CSV exports are straightforward to inspect and debug

Assumptions:
- The file contains at least a time column and a speed column
- If a lap column exists, it will be used to split laps
- If no lap column exists, the whole file is treated as one lap session
- The export already contains only the session start/end range, as requested

Usage:
    python racechrono_lap_compare.py your_export.csv

Optional:
    python racechrono_lap_compare.py your_export.csv --reference fastest
    python racechrono_lap_compare.py your_export.csv --reference 2

Dependencies:
    pip install pandas numpy matplotlib
"""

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
from matplotlib.ticker import FuncFormatter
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

    out.attrs["time_col"] = time_col
    out.attrs["speed_col"] = speed_col
    out.attrs["speed_unit_inferred"] = inferred_unit
    out.attrs["lap_col"] = lap_col
    out.attrs["distance_col"] = distance_col
    out.attrs["lat_col"] = lat_col
    out.attrs["lon_col"] = lon_col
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


def interpolate_lap_on_distance(lap: LapData, distance_grid_m: np.ndarray) -> pd.DataFrame:
    src = lap.df
    src_dist = src["lap_distance_m"].to_numpy(dtype=float)
    src_time = src["lap_elapsed_s"].to_numpy(dtype=float)
    src_speed_kph = src["speed_kph"].to_numpy(dtype=float)

    # Deduplicate distance values to keep np.interp happy.
    unique_dist, unique_idx = np.unique(src_dist, return_index=True)
    unique_time = src_time[unique_idx]
    unique_speed_kph = src_speed_kph[unique_idx]

    interp_time = np.interp(distance_grid_m, unique_dist, unique_time)
    interp_speed_kph = np.interp(distance_grid_m, unique_dist, unique_speed_kph)

    return pd.DataFrame(
        {
            "distance_m": distance_grid_m,
            "time_s": interp_time,
            "speed_kph": interp_speed_kph,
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


def plot_track_map(laps: List[LapData]) -> None:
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

    ax.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        title="Drivers / Files",
    )

    ax.set_title("Track Map with Speed-Colored Racing Line")
    ax.set_axis_off()
    plt.tight_layout()


def plot_results(laps: List[LapData], comparisons: Dict[int, pd.DataFrame], reference_lap: LapData) -> None:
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

    ax1.set_title(f"Speed vs Distance (Reference: {reference_lap.source_name})")
    ax1.set_xlabel("Distance (m)")
    ax1.set_ylabel("Speed (km/h)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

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
    ax2.set_title(f"Delta Time vs Distance (Reference: {reference_lap.source_name})")
    ax2.set_xlabel("Distance (m)")
    ax2.set_ylabel("Delta Time")
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda y, _: format_seconds_delta(y)))
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plot_track_map(laps)
    plt.tight_layout()
    plt.show()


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
    combined_rows: List[pd.DataFrame] = []
    lap_offset = 0

    print("CSV files found:")
    for csv_file in csv_files:
        print(f"  - {csv_file.name}")
    print()

    for csv_file in csv_files:
        raw_df = load_csv(csv_file)
        df = preprocess_dataframe(raw_df)
        laps = split_laps(df)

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
        combined_rows.append(df)

    if not all_laps:
        raise ValueError("No valid laps were found in the CSV files next to the script.")

    combined_df = pd.concat(combined_rows, ignore_index=True)
    reference_lap = choose_reference_lap(all_laps, "fastest")
    comparisons = build_comparison_table(all_laps, reference_lap, grid_step_m=grid_step_m)

    print_summary(combined_df, all_laps, reference_lap)
    plot_results(all_laps, comparisons, reference_lap)


if __name__ == "__main__":
    main()
