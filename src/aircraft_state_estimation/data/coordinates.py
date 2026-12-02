"""Convert WGS84 aircraft positions into trajectory-local ENU coordinates."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyproj import Transformer

GEODETIC_TO_ECEF = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)


def add_local_enu_coordinates(
    frame: pd.DataFrame,
    *,
    altitude_column: str = "baro_altitude_m",
) -> pd.DataFrame:
    """Add east/north/up metres relative to each trajectory's first position.

    ECEF is used as an intermediate coordinate system, avoiding longitude-wrap
    and UTM-zone problems. Reference coordinates are stored on every row so the
    local frame is reproducible and invertible.
    """
    required = {"trajectory_id", "latitude_deg", "longitude_deg", altitude_column}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing coordinate columns: {sorted(missing)}")

    df = frame.copy()
    altitude = pd.to_numeric(df[altitude_column], errors="coerce")
    longitude = pd.to_numeric(df["longitude_deg"], errors="coerce")
    latitude = pd.to_numeric(df["latitude_deg"], errors="coerce")
    valid = longitude.notna() & latitude.notna() & altitude.notna()

    x_ecef = np.full(len(df), np.nan)
    y_ecef = np.full(len(df), np.nan)
    z_ecef = np.full(len(df), np.nan)
    x_ecef[valid], y_ecef[valid], z_ecef[valid] = GEODETIC_TO_ECEF.transform(
        longitude[valid].to_numpy(),
        latitude[valid].to_numpy(),
        altitude[valid].to_numpy(),
    )
    df["x_ecef_m"] = x_ecef
    df["y_ecef_m"] = y_ecef
    df["z_ecef_m"] = z_ecef

    reference = (
        df.loc[valid]
        .sort_values(["trajectory_id", "timestamp_s"], kind="stable")
        .groupby("trajectory_id", sort=False)
        .first()[
            [
                "latitude_deg",
                "longitude_deg",
                altitude_column,
                "x_ecef_m",
                "y_ecef_m",
                "z_ecef_m",
            ]
        ]
        .rename(
            columns={
                "latitude_deg": "reference_latitude_deg",
                "longitude_deg": "reference_longitude_deg",
                altitude_column: "reference_altitude_m",
                "x_ecef_m": "reference_x_ecef_m",
                "y_ecef_m": "reference_y_ecef_m",
                "z_ecef_m": "reference_z_ecef_m",
            }
        )
    )
    df = df.join(reference, on="trajectory_id")

    lat0 = np.deg2rad(df["reference_latitude_deg"].astype(float).to_numpy())
    lon0 = np.deg2rad(df["reference_longitude_deg"].astype(float).to_numpy())
    dx = df["x_ecef_m"].to_numpy() - df["reference_x_ecef_m"].to_numpy()
    dy = df["y_ecef_m"].to_numpy() - df["reference_y_ecef_m"].to_numpy()
    dz = df["z_ecef_m"].to_numpy() - df["reference_z_ecef_m"].to_numpy()

    df["east_m"], df["north_m"], df["up_m"] = _ecef_to_enu(dx, dy, dz, lat0, lon0)

    # Heading, speed, and vertical rate describe velocity in the ENU frame at
    # the aircraft's own position. Rotate it through ECEF into the reference
    # frame so velocity and position share one frame; otherwise the frames
    # diverge with distance from the reference (about 1 degree per 111 km).
    heading_rad = np.deg2rad(pd.to_numeric(df["heading_deg"], errors="coerce"))
    speed = pd.to_numeric(df["ground_speed_mps"], errors="coerce")
    point_east = (speed * np.sin(heading_rad)).to_numpy(dtype=float)
    point_north = (speed * np.cos(heading_rad)).to_numpy(dtype=float)
    point_up = pd.to_numeric(df["vertical_rate_mps"], errors="coerce").to_numpy(
        dtype=float
    )
    velocity_ecef = _enu_to_ecef(
        point_east,
        point_north,
        point_up,
        np.deg2rad(latitude.to_numpy(dtype=float)),
        np.deg2rad(longitude.to_numpy(dtype=float)),
    )
    (
        df["velocity_east_mps"],
        df["velocity_north_mps"],
        df["velocity_up_mps"],
    ) = _ecef_to_enu(*velocity_ecef, lat0, lon0)
    df["coordinate_frame"] = "trajectory_local_enu_wgs84"
    return df


def _ecef_to_enu(
    dx: np.ndarray,
    dy: np.ndarray,
    dz: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate ECEF vector components into the ENU frame at (lat, lon)."""
    east = -np.sin(lon) * dx + np.cos(lon) * dy
    north = (
        -np.sin(lat) * np.cos(lon) * dx
        - np.sin(lat) * np.sin(lon) * dy
        + np.cos(lat) * dz
    )
    up = (
        np.cos(lat) * np.cos(lon) * dx
        + np.cos(lat) * np.sin(lon) * dy
        + np.sin(lat) * dz
    )
    return east, north, up


def _enu_to_ecef(
    east: np.ndarray,
    north: np.ndarray,
    up: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate ENU vector components at (lat, lon) into ECEF (transpose)."""
    dx = (
        -np.sin(lon) * east
        - np.sin(lat) * np.cos(lon) * north
        + np.cos(lat) * np.cos(lon) * up
    )
    dy = (
        np.cos(lon) * east
        - np.sin(lat) * np.sin(lon) * north
        + np.cos(lat) * np.sin(lon) * up
    )
    dz = np.cos(lat) * north + np.sin(lat) * up
    return dx, dy, dz
