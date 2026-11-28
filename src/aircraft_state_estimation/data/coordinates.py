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

    df["east_m"] = -np.sin(lon0) * dx + np.cos(lon0) * dy
    df["north_m"] = (
        -np.sin(lat0) * np.cos(lon0) * dx
        - np.sin(lat0) * np.sin(lon0) * dy
        + np.cos(lat0) * dz
    )
    df["up_m"] = (
        np.cos(lat0) * np.cos(lon0) * dx
        + np.cos(lat0) * np.sin(lon0) * dy
        + np.sin(lat0) * dz
    )

    heading_rad = np.deg2rad(df["heading_deg"].astype(float))
    df["velocity_east_mps"] = df["ground_speed_mps"] * np.sin(heading_rad)
    df["velocity_north_mps"] = df["ground_speed_mps"] * np.cos(heading_rad)
    df["velocity_up_mps"] = df["vertical_rate_mps"]
    df["coordinate_frame"] = "trajectory_local_enu_wgs84"
    return df
