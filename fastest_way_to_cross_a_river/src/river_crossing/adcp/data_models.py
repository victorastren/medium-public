"""Core data structures, configuration loader, and Parquet/NetCDF I/O helpers for Phase 2 ADCP analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
from pathlib import Path
import tomllib
from typing import Any
import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.io import netcdf_file


def _load_pyarrow() -> tuple[Any, Any]:
    """Import pyarrow and pyarrow.parquet, raising an actionable error if missing."""
    try:
        pa = importlib.import_module("pyarrow")
        pq = importlib.import_module("pyarrow.parquet")
        return pa, pq
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required for Parquet I/O. Install project dependencies with "
            "'pip install -e .' or 'pip install pyarrow'."
        ) from exc


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame to Apache Parquet format directly via pyarrow.parquet."""
    pa, pq = _load_pyarrow()

    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: list[Any] = []
    names: list[str] = []
    for col in df.columns:
        names.append(str(col))
        s = df[col]
        if pd.api.types.is_object_dtype(s.dtype) or pd.api.types.is_string_dtype(s.dtype):
            arrays.append(pa.array([None if pd.isna(v) else str(v) for v in s.tolist()], type=pa.string()))
        elif pd.api.types.is_bool_dtype(s.dtype):
            arrays.append(pa.array(s.to_numpy(dtype=bool), type=pa.bool_()))
        elif pd.api.types.is_integer_dtype(s.dtype):
            arrays.append(pa.array(s.to_numpy(dtype=np.int64), type=pa.int64()))
        else:
            arrays.append(pa.array(s.to_numpy(dtype=np.float64), type=pa.float64()))
    table = pa.Table.from_arrays(arrays, names=names)
    pq.write_table(table, str(path), compression="snappy")


def read_parquet(path: Path) -> pd.DataFrame:
    """Read a DataFrame from Apache Parquet format directly via pyarrow.parquet."""
    _, pq = _load_pyarrow()

    table = pq.read_table(str(path))
    return pd.DataFrame({name: table.column(name).to_pylist() for name in table.column_names})


def write_netcdf_dataset(
    path: Path,
    dimensions: dict[str, int],
    variables: dict[str, tuple[tuple[str, ...], NDArray[Any], dict[str, Any]]],
    global_attrs: dict[str, Any] | None = None,
) -> None:
    """Write multidimensional arrays and metadata to a standard NetCDF-3 (.nc) file via SciPy."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with netcdf_file(str(path), "w", version=2) as nc:
        if global_attrs:
            for k, v in global_attrs.items():
                setattr(nc, k, v)
        for dim_name, dim_len in dimensions.items():
            nc.createDimension(dim_name, int(dim_len))
        for var_name, (dim_tuple, arr, attrs) in variables.items():
            np_arr = np.asarray(arr)
            if np_arr.dtype.kind in ("U", "S", "O"):
                # Encode string coordinates as fixed-length character arrays
                str_list = [str(x) for x in np_arr.ravel()]
                max_len = max((len(s) for s in str_list), default=1)
                char_dim = f"{var_name}_strlen"
                if char_dim not in dimensions:
                    nc.createDimension(char_dim, max_len)
                var = nc.createVariable(var_name, "c", (*dim_tuple, char_dim))
                buf = np.full((len(str_list), max_len), b" ", dtype="S1")
                for idx, s in enumerate(str_list):
                    enc = s.encode("ascii", errors="replace")
                    buf[idx, : len(enc)] = list(enc.decode("ascii"))
                var[:] = buf.reshape((*np_arr.shape, max_len))
            elif np_arr.dtype == np.bool_:
                var = nc.createVariable(var_name, "b", dim_tuple)
                var[:] = np_arr.astype(np.int8)
            elif np.issubdtype(np_arr.dtype, np.integer):
                var = nc.createVariable(var_name, "i", dim_tuple)
                var[:] = np_arr.astype(np.int32)
            else:
                var = nc.createVariable(var_name, "d", dim_tuple)
                var[:] = np_arr.astype(np.float64)
            for ak, av in attrs.items():
                setattr(var, ak, av)


@dataclass(frozen=True)
class Phase2Config:
    """Centralized configuration for Phase 2 Pyrimont ADCP empirical analysis."""

    raw_dict: dict[str, Any]
    project_root: Path

    @classmethod
    def from_toml(cls, toml_path: Path | None = None) -> Phase2Config:
        if toml_path is None:
            root = Path(__file__).resolve().parents[3]
            toml_path = root / "config" / "phase2.toml"
        else:
            toml_path = Path(toml_path).resolve()
            root = toml_path.parent.parent
        with open(toml_path, "rb") as f:
            data = tomllib.load(f)
        return cls(raw_dict=data, project_root=root)

    @property
    def archive_path(self) -> Path:
        rel = self.raw_dict["dataset"]["archive"]
        p = Path(rel)
        return p if p.is_absolute() else (self.project_root / p)

    @property
    def sections(self) -> list[str]:
        return list(self.raw_dict["dataset"]["sections"])

    @property
    def sessions(self) -> list[str]:
        return list(self.raw_dict["dataset"]["sessions"])

    @property
    def published_discharges(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.raw_dict["dataset"].get("published_discharges_m3_s", {}).items()}

    @property
    def hydraulic_stages(self) -> dict[str, Any]:
        return dict(self.raw_dict.get("hydraulic_stages", {}))

    @property
    def stable_stages(self) -> list[str]:
        return list(self.hydraulic_stages.get("stable_stages", self.sessions))

    @property
    def seed(self) -> int:
        return int(self.raw_dict["random"]["seed"])

    @property
    def qc(self) -> dict[str, Any]:
        return dict(self.raw_dict["quality_control"])

    @property
    def profiles(self) -> dict[str, Any]:
        return dict(self.raw_dict["profiles"])

    @property
    def vertical(self) -> dict[str, Any]:
        return dict(self.raw_dict["vertical"])

    @property
    def uncertainty(self) -> dict[str, Any]:
        return dict(self.raw_dict["uncertainty"])

    @property
    def near_bank(self) -> dict[str, Any]:
        return dict(self.raw_dict["near_bank"])

    @property
    def navigation_validation(self) -> dict[str, Any]:
        return dict(self.raw_dict["navigation_validation"])

    @property
    def section_8_4(self) -> dict[str, Any]:
        return dict(self.raw_dict.get("section_8_4", {}))


@dataclass
class RawADCPTransect:
    """Unmodified MATLAB export structures for a single SonTek RiverSurveyor transect."""

    transect_id: str
    archive_path: str
    session_id: str
    section_id: str
    team_id: str
    instrument_model: str
    mat_data: dict[str, Any]


@dataclass
class ADCPTransect:
    """Standardized ADCP transect keeping raw observations, geometry, and QC flags separate (Section 2.2.6)."""

    transect_id: str
    archive_path: str
    session_id: str
    section_id: str
    team_id: str
    instrument_serial: str
    instrument_type: str
    time_s: NDArray[np.float64]                        # (n_ens,) seconds since 2000-01-01 00:00:00
    step: NDArray[np.int32]                            # (n_ens,) 2=start edge, 3=main transect, 4=end edge
    temperature_c: NDArray[np.float64]                 # (n_ens,)
    longitude: NDArray[np.float64]                     # (n_ens,) deg WGS84
    latitude: NDArray[np.float64]                      # (n_ens,) deg WGS84
    easting_m: NDArray[np.float64]                     # (n_ens,) EPSG:32631 UTM Easting [m] (NaN if no GPS)
    northing_m: NDArray[np.float64]                    # (n_ens,) EPSG:32631 UTM Northing [m] (NaN if no GPS)
    gps_utm_raw: NDArray[np.float64]                   # (n_ens, 2) original exported GPS.UTM
    hdop: NDArray[np.float64]                          # (n_ens,)
    gps_quality: NDArray[np.int32]                     # (n_ens,)
    track_enu_m: NDArray[np.float64]                   # (n_ens, 2) Summary.Track relative ENU [m]
    track_reference: NDArray[np.int32]                 # (n_ens,) ensemble track reference code
    depth_m: NDArray[np.float64]                       # (n_ens,) Summary.Depth [m]
    vb_depth_m: NDArray[np.float64]                    # (n_ens,) Vertical-beam depth [m]
    bt_depth_m: NDArray[np.float64]                    # (n_ens,) Bottom-track 4-beam depth [m]
    cell_start_m: NDArray[np.float64]                  # (n_ens,) Top of cell 0 below water surface [m]
    cell_size_m: NDArray[np.float64]                   # (n_ens,) Cell thickness [m]
    cell_depth_m: NDArray[np.float64]                  # (n_ens, n_cells) Cell center depth z > 0 [m]
    cell_top_m: NDArray[np.float64]                    # (n_ens, n_cells) Cell upper boundary z^- [m]
    cell_bottom_m: NDArray[np.float64]                 # (n_ens, n_cells) Cell lower boundary z^+ [m]
    velocity_enu: NDArray[np.float64]                  # (n_ens, n_cells, 3) [East, North, Up] [m/s]
    velocity_diff: NDArray[np.float64]                 # (n_ens, n_cells) 4th channel difference velocity [m/s]
    vel_stddev: NDArray[np.float64]                    # (n_ens, n_cells, 4)
    snr_db: NDArray[np.float64]                        # (n_ens, n_cells, 4)
    correlation: NDArray[np.float64]                   # (n_ens, n_cells, 4)
    depth_averaged_velocity_enu: NDArray[np.float64]   # (n_ens, 2) Summary.Mean_Vel [East, North] [m/s]
    boat_velocity_enu: NDArray[np.float64]             # (n_ens, 2) Summary.Boat_Vel [East, North] [m/s]
    bt_velocity_enu: NDArray[np.float64]               # (n_ens, 2) BottomTrack.BT_Vel [East, North] [m/s]
    summary_cells: NDArray[np.int32]                   # (n_ens,) Summary.Cells count
    pitch_deg: NDArray[np.float64]                     # (n_ens,)
    roll_deg: NDArray[np.float64]                      # (n_ens,)
    valid_ensemble: NDArray[np.bool_]                  # (n_ens,) baseline QC ensemble acceptance mask
    valid_cell: NDArray[np.bool_]                      # (n_ens, n_cells) baseline QC cell acceptance mask
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_ensembles(self) -> int:
        return int(self.time_s.size)

    @property
    def n_depth_cells(self) -> int:
        return int(self.velocity_enu.shape[1])


@dataclass(frozen=True)
class SectionGeometry:
    """Common local right-handed river reference frame (e_x downstream, e_y Right-to-Left bank)."""

    section_id: str
    r0_easting_m: float
    r0_northing_m: float
    e_x_east: float
    e_x_north: float
    e_y_east: float
    e_y_north: float
    transverse_azimuth_deg: float
    downstream_azimuth_deg: float
    meridian_convergence_deg: float
    n_gps_transects_used: int

    @property
    def r0(self) -> NDArray[np.float64]:
        return np.array([self.r0_easting_m, self.r0_northing_m], dtype=np.float64)

    @property
    def e_x(self) -> NDArray[np.float64]:
        return np.array([self.e_x_east, self.e_x_north], dtype=np.float64)

    @property
    def e_y(self) -> NDArray[np.float64]:
        return np.array([self.e_y_east, self.e_y_north], dtype=np.float64)


@dataclass
class RegisteredTransect:
    """Transect with local river coordinates and rotated velocity components attached."""

    transect: ADCPTransect
    section_geometry: SectionGeometry
    registration_method: str                   # "gps_utm" or "bottom_track_projected"
    crossing_direction: str                    # "R_to_L" or "L_to_R"
    start_edge_inverted: bool                  # True if field operator mis-entered startEdge
    x_local_m: NDArray[np.float64]             # (n_ens,) longitudinal offset from section [m]
    y_section_raw_m: NDArray[np.float64]       # (n_ens,) unshifted transverse coord before bank shift [m]
    y_river_m: NDArray[np.float64]             # (n_ens,) bank-registered transverse coord y in [0, L_river] [m]
    u_x_cell: NDArray[np.float64]              # (n_ens, n_cells) downstream water velocity [m/s]
    u_y_cell: NDArray[np.float64]              # (n_ens, n_cells) transverse water velocity (R->L) [m/s]
    u_x_depth_avg: NDArray[np.float64]         # (n_ens,) rotated Summary.Mean_Vel downstream [m/s]
    u_y_depth_avg: NDArray[np.float64]         # (n_ens,) rotated Summary.Mean_Vel transverse [m/s]
    diagnostics: dict[str, Any] = field(default_factory=dict)
