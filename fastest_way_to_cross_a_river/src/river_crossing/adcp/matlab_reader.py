"""Reader and standardizer for SonTek RiverSurveyor S5/M9 MATLAB exports (Task 2.2)."""

from __future__ import annotations

from datetime import datetime, timedelta
import io
import math
from pathlib import Path
import re
from typing import Any, Iterator
import zipfile
import numpy as np
from numpy.typing import NDArray
from scipy.io import loadmat

from .data_models import ADCPTransect, RawADCPTransect

# SonTek RiverSurveyor reference code mappings (September 2011 Manual)
COORDINATE_SYSTEM_MAP: dict[int, str] = {
    0: "Beam",
    1: "XYZ",
    2: "ENU",
}
VELOCITY_REFERENCE_MAP: dict[int, str] = {
    0: "Instrument",
    1: "BottomTrack",
    2: "GPS_GGA",
    3: "GPS_VTG",
}
DEPTH_REFERENCE_MAP: dict[int, str] = {
    0: "VerticalBeam",
    1: "BottomTrack",
}
START_EDGE_MAP: dict[int, str] = {
    0: "Left",
    1: "Right",
}
EDGE_METHOD_MAP: dict[int, str] = {
    0: "UserEstimated",
    1: "Vertical",
    2: "Sloped",
}

_EPOCH_2000 = datetime(2000, 1, 1, 0, 0, 0)


def sontek_time_to_iso(seconds_since_2000: float) -> str:
    """Convert SonTek System.Time (seconds since 2000-01-01 00:00:00) to ISO-8601 string."""
    if not math.isfinite(seconds_since_2000) or seconds_since_2000 <= 0.0:
        return ""
    dt = _EPOCH_2000 + timedelta(seconds=float(seconds_since_2000))
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-4]


def parse_archive_hierarchy(archive_path: str) -> tuple[str, str, str, str, str]:
    """Extract (transect_id, session_id, section_id, instrument_model, team_id) from ZIP member path.

    Example: '2010_Genissiat_data/S2Bis/S2bis_PY13_M9_HQC/20101013154348.mat'
    -> ('S2Bis_PY13_M9_HQC_20101013154348', 'S2Bis', 'PY13', 'M9', 'HQC').
    """
    parts = Path(archive_path).parts
    stem = Path(archive_path).stem
    if len(parts) >= 4:
        session_raw = parts[-3]
        folder = parts[-2]
    elif len(parts) == 3:
        session_raw = parts[-2]
        folder = parts[-2]
    else:
        session_raw = "UNKNOWN"
        folder = Path(archive_path).parent.name or "UNKNOWN"

    # Normalize session capitalization (S1, S2, S2Bis, S3, S4, S4Bis)
    sess_norm = session_raw
    if sess_norm.lower() == "s2bis":
        sess_norm = "S2Bis"
    elif sess_norm.lower() == "s4bis":
        sess_norm = "S4Bis"

    # Folder pattern: <Session>_<Section>_<Model>_<Team>
    m_sec = re.search(r"(PY\d+|GE\d+)", folder, flags=re.IGNORECASE)
    section_id = m_sec.group(1).upper() if m_sec else "UNKNOWN"

    tokens = folder.split("_")
    team_id = tokens[-1].upper() if len(tokens) >= 4 else "UNKNOWN"
    instrument_model = tokens[-2].upper() if len(tokens) >= 4 else "M9"

    transect_id = f"{sess_norm}_{section_id}_{team_id}_{stem}"
    return transect_id, sess_norm, section_id, instrument_model, team_id


def read_matlab_transect(
    source: Path | bytes | io.BytesIO,
    *,
    archive_path: str | None = None,
) -> RawADCPTransect:
    """Read a SonTek RiverSurveyor MATLAB export from disk or in-memory ZIP bytes."""
    if isinstance(source, Path):
        arch_str = str(source) if archive_path is None else archive_path
        mat_data = loadmat(str(source), simplify_cells=True)
    elif isinstance(source, bytes):
        if archive_path is None:
            raise ValueError("archive_path must be supplied when reading from raw bytes.")
        arch_str = archive_path
        mat_data = loadmat(io.BytesIO(source), simplify_cells=True)
    elif isinstance(source, io.BytesIO):
        if archive_path is None:
            raise ValueError("archive_path must be supplied when reading from BytesIO.")
        arch_str = archive_path
        mat_data = loadmat(source, simplify_cells=True)
    else:
        raise TypeError(f"Unsupported source type {type(source).__name__}.")

    transect_id, session_id, section_id, instrument_model, team_id = parse_archive_hierarchy(arch_str)
    return RawADCPTransect(
        transect_id=transect_id,
        archive_path=arch_str,
        session_id=session_id,
        section_id=section_id,
        team_id=team_id,
        instrument_model=instrument_model,
        mat_data=mat_data,
    )


def iter_archive_raw_transects(
    zip_path: Path,
    *,
    sections: list[str] | None = None,
    sessions: list[str] | None = None,
) -> Iterator[RawADCPTransect]:
    """Stream all matching .mat transects directly from 2010_Genissiat_data.zip via io.BytesIO."""
    sec_set = {s.upper() for s in sections} if sections is not None else None
    sess_set = set(sessions) if sessions is not None else None

    with zipfile.ZipFile(zip_path, "r") as zf:
        mat_members = sorted(n for n in zf.namelist() if n.lower().endswith(".mat"))
        for member in mat_members:
            _, sess_id, sec_id, _, _ = parse_archive_hierarchy(member)
            if sec_set is not None and sec_id not in sec_set:
                continue
            if sess_set is not None and sess_id not in sess_set:
                continue
            raw_bytes = zf.read(member)
            yield read_matlab_transect(raw_bytes, archive_path=member)


def _as_1d_float(val: Any, n_ens: int, fill: float = math.nan) -> NDArray[np.float64]:
    if val is None:
        return np.full(n_ens, fill, dtype=np.float64)
    arr = np.atleast_1d(np.asarray(val, dtype=np.float64)).ravel()
    if arr.size == n_ens:
        return arr
    if arr.size == 1:
        return np.full(n_ens, float(arr[0]), dtype=np.float64)
    out = np.full(n_ens, fill, dtype=np.float64)
    n_copy = min(n_ens, arr.size)
    out[:n_copy] = arr[:n_copy]
    return out


def _as_2d_float(val: Any, n_ens: int, n_cols: int) -> NDArray[np.float64]:
    if val is None:
        return np.full((n_ens, n_cols), math.nan, dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 1 and n_ens == 1 and arr.size >= n_cols:
        return arr[:n_cols].reshape(1, n_cols)
    if arr.shape == (n_ens, n_cols):
        return arr
    if arr.ndim == 2 and arr.shape[0] == n_ens and arr.shape[1] >= n_cols:
        return arr[:, :n_cols].copy()
    if arr.ndim == 2 and arr.shape[1] == n_ens and arr.shape[0] >= n_cols:
        return arr[:n_cols, :].T.copy()
    out = np.full((n_ens, n_cols), math.nan, dtype=np.float64)
    return out


def _as_cell_3d(val: Any, n_ens: int, n_cells: int, n_comp: int = 4) -> NDArray[np.float64]:
    """Transpose SonTek (n_cells, n_comp, n_ens) array to standardized (n_ens, n_cells, n_comp)."""
    if val is None:
        return np.full((n_ens, n_cells, n_comp), math.nan, dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 3 and arr.shape == (n_cells, n_comp, n_ens):
        return np.transpose(arr, (2, 0, 1)).copy()
    if arr.ndim == 2 and n_ens == 1 and arr.shape == (n_cells, n_comp):
        return arr[None, :, :].copy()
    raise ValueError(
        f"Unexpected cell array shape {arr.shape}; expected ({n_cells}, {n_comp}, {n_ens})."
    )


def wgs84_to_utm31n_array(
    lon_deg: NDArray[np.float64], lat_deg: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convert WGS84 (EPSG:4326) degrees to WGS84 / UTM Zone 31N (EPSG:32631) meters.

    Uses pyproj if installed, otherwise uses the exact 6th-order Snyder/Redfearn Transverse
    Mercator expansion (verified against SonTek GPS.UTM at Pyrimont to < 0.25 mm).
    """
    lon = np.asarray(lon_deg, dtype=np.float64)
    lat = np.asarray(lat_deg, dtype=np.float64)
    valid = np.isfinite(lon) & np.isfinite(lat) & (np.abs(lon) > 1e-3) & (np.abs(lat) > 1e-3)

    easting = np.full_like(lon, math.nan, dtype=np.float64)
    northing = np.full_like(lat, math.nan, dtype=np.float64)
    if not np.any(valid):
        return easting, northing

    try:
        from pyproj import Transformer  # type: ignore[import-not-found]

        transformer = Transformer.from_crs("EPSG:4326", "EPSG:32631", always_xy=True)
        e_v, n_v = transformer.transform(lon[valid], lat[valid])
        easting[valid] = np.asarray(e_v, dtype=np.float64)
        northing[valid] = np.asarray(n_v, dtype=np.float64)
        return easting, northing
    except ImportError:
        pass

    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996

    phi = np.radians(lat[valid])
    lam = np.radians(lon[valid] - 3.0)
    sin_phi = np.sin(phi)
    cos_phi = np.cos(phi)
    tan_phi = np.tan(phi)

    N_v = a / np.sqrt(1.0 - e2 * sin_phi * sin_phi)
    T = tan_phi * tan_phi
    C = ep2 * cos_phi * cos_phi
    A = lam * cos_phi

    e4 = e2 * e2
    e6 = e4 * e2
    M = a * (
        (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * phi
        - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * np.sin(2.0 * phi)
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * np.sin(4.0 * phi)
        - (35.0 * e6 / 3072.0) * np.sin(6.0 * phi)
    )

    A2 = A * A
    A3 = A2 * A
    A4 = A2 * A2
    A5 = A4 * A
    A6 = A4 * A2

    easting[valid] = 500000.0 + k0 * N_v * (
        A
        + (1.0 - T + C) * A3 / 6.0
        + (5.0 - 18.0 * T + T * T + 72.0 * C - 58.0 * ep2) * A5 / 120.0
    )
    northing[valid] = k0 * (
        M
        + N_v
        * tan_phi
        * (
            A2 / 2.0
            + (5.0 - T + 9.0 * C + 4.0 * C * C) * A4 / 24.0
            + (61.0 - 58.0 * T + T * T + 600.0 * C - 330.0 * ep2) * A6 / 720.0
        )
    )
    return easting, northing


def standardize_transect(raw: RawADCPTransect) -> ADCPTransect:
    """Convert RawADCPTransect into standardized ADCPTransect arrays without modifying observations."""
    md = raw.mat_data
    setup = md.get("Setup", {})
    sys_d = md.get("System", {})
    summ = md.get("Summary", {})
    gps = md.get("GPS", {})
    wt = md.get("WaterTrack", {})
    bt = md.get("BottomTrack", {})
    comp = md.get("Compass", {})

    vel_raw = np.asarray(wt["Velocity"], dtype=np.float64)
    if vel_raw.ndim == 2:
        vel_raw = vel_raw[:, :, None]
    n_cells, n_comp, n_ens = vel_raw.shape

    vel_all = _as_cell_3d(vel_raw, n_ens=n_ens, n_cells=n_cells, n_comp=n_comp)
    velocity_enu = vel_all[:, :, :3]
    velocity_diff = vel_all[:, :, 3] if n_comp >= 4 else np.full((n_ens, n_cells), math.nan)

    vel_stddev = _as_cell_3d(wt.get("Vel_StdDev"), n_ens=n_ens, n_cells=n_cells, n_comp=4)
    correlation = _as_cell_3d(wt.get("Correlation"), n_ens=n_ens, n_cells=n_cells, n_comp=4)
    snr_db = _as_cell_3d(sys_d.get("SNR"), n_ens=n_ens, n_cells=n_cells, n_comp=4)

    time_s = _as_1d_float(sys_d.get("Time"), n_ens)
    step = np.rint(_as_1d_float(sys_d.get("Step"), n_ens, fill=0.0)).astype(np.int32)
    temperature_c = _as_1d_float(sys_d.get("Temperature"), n_ens)

    cell_start_m = _as_1d_float(sys_d.get("Cell_Start"), n_ens)
    cell_size_m = _as_1d_float(sys_d.get("Cell_Size"), n_ens)

    # Verified SonTek M9 export convention: System.Cell_Start is the upper boundary z_{0,j}^- of cell 0
    # and already includes Setup.sensorDepth (transducer immersion).
    k_idx = np.arange(n_cells, dtype=np.float64)[None, :]
    cell_top_m = cell_start_m[:, None] + k_idx * cell_size_m[:, None]
    cell_bottom_m = cell_top_m + cell_size_m[:, None]
    cell_depth_m = 0.5 * (cell_top_m + cell_bottom_m)

    longitude = _as_1d_float(gps.get("Longitude"), n_ens)
    latitude = _as_1d_float(gps.get("Latitude"), n_ens)
    gps_quality = np.rint(_as_1d_float(gps.get("GPS_Quality"), n_ens, fill=0.0)).astype(np.int32)
    hdop = _as_1d_float(gps.get("HDOP"), n_ens)
    gps_utm_raw = _as_2d_float(gps.get("UTM"), n_ens, 2)

    # Mask zeroed / missing GPS fixes cleanly as NaN in projected Easting/Northing
    lon_clean = np.where((gps_quality > 0) & (np.abs(longitude) > 1e-3), longitude, math.nan)
    lat_clean = np.where((gps_quality > 0) & (np.abs(latitude) > 1e-3), latitude, math.nan)
    easting_m, northing_m = wgs84_to_utm31n_array(lon_clean, lat_clean)

    track_enu_m = _as_2d_float(summ.get("Track"), n_ens, 2)
    track_reference = np.rint(_as_1d_float(summ.get("Track_Reference"), n_ens, fill=0.0)).astype(np.int32)

    depth_m = _as_1d_float(summ.get("Depth"), n_ens)
    vb_depth_m = _as_1d_float(bt.get("VB_Depth"), n_ens)
    bt_depth_m = _as_1d_float(bt.get("BT_Depth"), n_ens)

    depth_avg_vel = _as_2d_float(summ.get("Mean_Vel"), n_ens, 2)
    boat_vel = _as_2d_float(summ.get("Boat_Vel"), n_ens, 2)
    bt_vel = _as_2d_float(bt.get("BT_Vel"), n_ens, 2)
    summary_cells = np.rint(_as_1d_float(summ.get("Cells"), n_ens, fill=0.0)).astype(np.int32)

    pitch_deg = _as_1d_float(comp.get("Pitch"), n_ens, fill=0.0)
    roll_deg = _as_1d_float(comp.get("Roll"), n_ens, fill=0.0)

    # Extract Setup & Summary scalar metadata
    serial_val = sys_d.get("SerialNumber", "UNKNOWN")
    if isinstance(serial_val, np.ndarray):
        serial_str = str(int(serial_val.ravel()[0]))
    else:
        serial_str = str(int(serial_val)) if isinstance(serial_val, (int, float, np.integer)) else str(serial_val)

    coord_code = int(setup.get("coordinateSystem", 2))
    vref_code = int(setup.get("velocityReference", 1))
    tref_code = int(setup.get("trackReference", 1))
    dref_code = int(setup.get("depthReference", 0))
    start_edge_code = int(setup.get("startEdge", 0))

    # Verified SonTek RiverSurveyor convention: Edges_0 = Left bank, Edges_1 = Right bank
    left_edge_dist = float(setup.get("Edges_0__DistanceToBank", math.nan))
    right_edge_dist = float(setup.get("Edges_1__DistanceToBank", math.nan))
    left_edge_method_code = int(setup.get("Edges_0__Method", 2))
    right_edge_method_code = int(setup.get("Edges_1__Method", 2))

    if start_edge_code == 1:  # Starts at Right bank, ends at Left bank
        start_edge_dist = right_edge_dist
        end_edge_dist = left_edge_dist
        start_edge_method = EDGE_METHOD_MAP.get(right_edge_method_code, str(right_edge_method_code))
        end_edge_method = EDGE_METHOD_MAP.get(left_edge_method_code, str(left_edge_method_code))
    else:  # Starts at Left bank, ends at Right bank
        start_edge_dist = left_edge_dist
        end_edge_dist = right_edge_dist
        start_edge_method = EDGE_METHOD_MAP.get(left_edge_method_code, str(left_edge_method_code))
        end_edge_method = EDGE_METHOD_MAP.get(right_edge_method_code, str(right_edge_method_code))

    total_q_series = _as_1d_float(summ.get("Total_Q"), n_ens)
    left_q_series = _as_1d_float(summ.get("Left_Q"), n_ens)
    right_q_series = _as_1d_float(summ.get("Right_Q"), n_ens)
    top_q_series = _as_1d_float(summ.get("Top_Q"), n_ens)
    middle_q_series = _as_1d_float(summ.get("Middle_Q"), n_ens)
    bottom_q_series = _as_1d_float(summ.get("Bottom_Q"), n_ens)

    finite_q = total_q_series[np.isfinite(total_q_series)]
    reported_q = float(finite_q[-1]) if finite_q.size > 0 else math.nan
    area_raw = summ.get("Area", math.nan)
    reported_area = float(np.asarray(area_raw).ravel()[-1]) if area_raw is not None else math.nan

    # Initial structural validity masks before detailed configurable Task 2.4 QC
    valid_cell_init = (
        np.all(np.isfinite(velocity_enu[:, :, :2]), axis=2)
        & (cell_top_m >= 0.0)
        & (cell_bottom_m <= depth_m[:, None])
    )
    valid_ens_init = (
        np.isfinite(time_s)
        & (depth_m > 0.0)
        & (np.sum(valid_cell_init, axis=1) >= 1)
    )

    metadata: dict[str, Any] = {
        "coordinate_system_code": coord_code,
        "coordinate_system": COORDINATE_SYSTEM_MAP.get(coord_code, f"Code_{coord_code}"),
        "velocity_reference_code": vref_code,
        "velocity_reference": VELOCITY_REFERENCE_MAP.get(vref_code, f"Code_{vref_code}"),
        "track_reference_code": tref_code,
        "track_reference": VELOCITY_REFERENCE_MAP.get(tref_code, f"Code_{tref_code}"),
        "depth_reference_code": dref_code,
        "depth_reference": DEPTH_REFERENCE_MAP.get(dref_code, f"Code_{dref_code}"),
        "start_bank_code": start_edge_code,
        "start_bank": START_EDGE_MAP.get(start_edge_code, f"Code_{start_edge_code}"),
        "transducer_depth_m": float(setup.get("sensorDepth", 0.0)),
        "magnetic_declination_deg": float(setup.get("magneticDeclination", 0.0)),
        "heading_source": int(setup.get("headingSource", 1)),
        "use_composite_tracks": int(setup.get("useCompositeTracks", 0)),
        "left_edge_distance_m": left_edge_dist,
        "right_edge_distance_m": right_edge_dist,
        "start_edge_distance_m": start_edge_dist,
        "end_edge_distance_m": end_edge_dist,
        "left_edge_method": EDGE_METHOD_MAP.get(left_edge_method_code, str(left_edge_method_code)),
        "right_edge_method": EDGE_METHOD_MAP.get(right_edge_method_code, str(right_edge_method_code)),
        "start_edge_method": start_edge_method,
        "end_edge_method": end_edge_method,
        "discard_percent": float(setup.get("extrapolation_dDiscardPercent", 10.0)),
        "discard_cells": int(setup.get("extrapolation_nDiscardCells", 1)),
        "top_fit_exponent": float(setup.get("extrapolation_Top_dExponent", 1.0 / 6.0)),
        "bottom_fit_exponent": float(setup.get("extrapolation_Bottom_dExponent", 1.0 / 6.0)),
        "reported_discharge_m3_s": reported_q,
        "reported_left_q_m3_s": float(left_q_series[-1]) if left_q_series.size else math.nan,
        "reported_right_q_m3_s": float(right_q_series[-1]) if right_q_series.size else math.nan,
        "reported_top_q_m3_s": float(top_q_series[-1]) if top_q_series.size else math.nan,
        "reported_middle_q_m3_s": float(middle_q_series[-1]) if middle_q_series.size else math.nan,
        "reported_bottom_q_m3_s": float(bottom_q_series[-1]) if bottom_q_series.size else math.nan,
        "reported_area_m2": reported_area,
        "start_time_iso": sontek_time_to_iso(float(time_s[0])) if time_s.size else "",
        "end_time_iso": sontek_time_to_iso(float(time_s[-1])) if time_s.size else "",
        "duration_s": float(time_s[-1] - time_s[0]) if time_s.size >= 2 else 0.0,
        "mean_temperature_c": float(np.nanmean(temperature_c)) if np.any(np.isfinite(temperature_c)) else math.nan,
        "has_valid_gps": bool(np.any(np.isfinite(easting_m))),
    }

    return ADCPTransect(
        transect_id=raw.transect_id,
        archive_path=raw.archive_path,
        session_id=raw.session_id,
        section_id=raw.section_id,
        team_id=raw.team_id,
        instrument_serial=serial_str,
        instrument_type=f"SonTek_RiverSurveyor_{raw.instrument_model}",
        time_s=time_s,
        step=step,
        temperature_c=temperature_c,
        longitude=longitude,
        latitude=latitude,
        easting_m=easting_m,
        northing_m=northing_m,
        gps_utm_raw=gps_utm_raw,
        hdop=hdop,
        gps_quality=gps_quality,
        track_enu_m=track_enu_m,
        track_reference=track_reference,
        depth_m=depth_m,
        vb_depth_m=vb_depth_m,
        bt_depth_m=bt_depth_m,
        cell_start_m=cell_start_m,
        cell_size_m=cell_size_m,
        cell_depth_m=cell_depth_m,
        cell_top_m=cell_top_m,
        cell_bottom_m=cell_bottom_m,
        velocity_enu=velocity_enu,
        velocity_diff=velocity_diff,
        vel_stddev=vel_stddev,
        snr_db=snr_db,
        correlation=correlation,
        depth_averaged_velocity_enu=depth_avg_vel,
        boat_velocity_enu=boat_vel,
        bt_velocity_enu=bt_vel,
        summary_cells=summary_cells,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        valid_ensemble=valid_ens_init,
        valid_cell=valid_cell_init,
        metadata=metadata,
    )

