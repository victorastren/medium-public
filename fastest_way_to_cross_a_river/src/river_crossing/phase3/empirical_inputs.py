"""Read-only loader for validated Phase 2B empirical profiles, fits, bathymetry, and bootstrap inputs."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any
import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.io import netcdf_file

from ..adcp.bathymetry import SessionBankGeometry
from ..adcp.data_models import read_parquet
from ..adcp.reconstruction import (
    ReconstructedScenario,
    build_session_reconstructions,
)
from ..adcp.uncertainty import bootstrap_transect_profiles, sort_transect_ids_chronologically
from ..flows.empirical import InterpolationMethod, RestrictedLongitudinalFlow
from .config import Phase3Config


@dataclass(frozen=True)
class ConnectedDepthComponent:
    """A single connected transverse interval where reconstructed depth satisfies h(y) >= h_min."""

    component_index: int
    y_min_m: float
    y_max_m: float
    width_m: float
    is_selected_primary: bool


@dataclass(frozen=True)
class StageAnalyticalFitSet:
    """Fitted analytical parameters from Phase 2B for one (section_id, stage_id)."""

    section_id: str
    stage_id: str
    empirical_e1_mean_U_m_s: float
    # Matched-U (Comparison A)
    m3_matched_p: float
    m3b_matched_a: float
    m3b_matched_b: float
    m3c_matched_a: float
    m3c_matched_b: float
    # Best-fit scale and shape (Comparison B)
    m1_best_U_m_s: float
    m2_best_U_m_s: float
    m3_best_U_m_s: float
    m3_best_p: float
    m3b_best_U_m_s: float
    m3b_best_a: float
    m3b_best_b: float
    m3c_best_U_m_s: float
    m3c_best_a: float
    m3c_best_b: float


class Phase2BRepository:
    """Read-only view over `outputs/phase2/` reconstructing exact empirical knot profiles."""

    def __init__(self, config: Phase3Config) -> None:
        self.config = config
        p2 = config.phase2_dir
        if not p2.is_dir():
            raise FileNotFoundError(f"Phase 2B output directory not found: {p2}")

        self.mean_profiles_df = pd.read_csv(p2 / "profiles" / "mean_velocity_profiles.csv")
        self.bathymetry_profiles_df = pd.read_csv(p2 / "bathymetry" / "bathymetry_profiles.csv")
        self.cross_section_geometry_df = pd.read_csv(p2 / "bathymetry" / "cross_section_geometry.csv")
        self.bank_position_estimates_df = pd.read_csv(p2 / "bathymetry" / "bank_position_estimates.csv")
        self.navigable_width_sensitivity_df = pd.read_csv(p2 / "bathymetry" / "navigable_width_sensitivity.csv")
        self.near_bank_scenarios_df = pd.read_csv(p2 / "reconstruction" / "near_bank_scenarios.csv")
        self.session_summary_df = pd.read_csv(p2 / "comparisons" / "session_summary.csv")
        self.analytical_fits_df = pd.read_csv(p2 / "comparisons" / "analytical_profile_fits.csv")
        self.shared_shape_df = pd.read_csv(p2 / "comparisons" / "shared_shape_comparison.csv")
        self.navigation_regression_df = pd.read_csv(
            p2 / "comparisons" / "navigation_integration_validation.csv"
        )
        self.bootstrap_summary_df = pd.read_csv(p2 / "uncertainty" / "bootstrap_summary.csv")
        self._transect_binned_df: pd.DataFrame | None = None

        self.bank_geometries = self._load_bank_geometries()
        self.scenarios = self._build_all_reconstructions()

    @property
    def transect_binned_df(self) -> pd.DataFrame:
        if self._transect_binned_df is None:
            self._transect_binned_df = read_parquet(
                self.config.phase2_dir / "profiles" / "transect_binned_profiles.parquet"
            )
        return self._transect_binned_df

    def _load_bank_geometries(self) -> dict[tuple[str, str], SessionBankGeometry]:
        geoms: dict[tuple[str, str], SessionBankGeometry] = {}
        sub = self.cross_section_geometry_df[
            np.isclose(self.cross_section_geometry_df["bin_width_m"], 1.0)
        ]
        for row in sub.to_dict("records"):
            sec = str(row["section_id"])
            stg = str(row["session_id"])
            geoms[(sec, stg)] = SessionBankGeometry(
                section_id=sec,
                session_id=stg,
                n_accepted_transects=int(row["n_accepted_transects"]),
                registration_mode=str(row["registration_mode"]),
                y_right_raw_median_m=0.0,
                y_left_raw_median_m=float(row["wetted_width_m"]),
                wetted_width_m=float(row["wetted_width_m"]),
                measured_y_min_m=float(row["measured_y_min_m"]),
                measured_y_max_m=float(row["measured_y_max_m"]),
                measured_width_m=float(row["measured_width_m"]),
                right_unmeasured_gap_m=float(row["right_unmeasured_gap_m"]),
                left_unmeasured_gap_m=float(row["left_unmeasured_gap_m"]),
                right_edge_method=str(row["right_edge_method"]),
                left_edge_method=str(row["left_edge_method"]),
                wetted_width_iqr_m=float(row["wetted_width_iqr_m"]),
            )
        return geoms

    def get_observed_knots(self, section_id: str, stage_id: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return `(y_obs_m, u_obs_m_s)` for well-supported 1 m upper-layer bins."""
        mp = self.mean_profiles_df
        grp = mp[
            (mp["section_id"] == section_id)
            & (mp["session_id"] == stage_id)
            & (mp["representation"] == "upper_025_075")
            & np.isclose(mp["bin_width_m"], 1.0)
            & (mp["well_supported"] == True)  # noqa: E712
        ].sort_values("y_center_m")
        if len(grp) < 3:
            raise ValueError(f"Insufficient well-supported bins for ({section_id}, {stage_id}).")
        return (
            grp["y_center_m"].to_numpy(dtype=np.float64),
            grp["u_x_mean_m_s"].to_numpy(dtype=np.float64),
        )

    def get_bathymetry_fine_grid(
        self, section_id: str, stage_id: str, n_fine: int = 2001
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Reconstruct exact Phase 2B piecewise-linear bathymetry `h(y)` on `[0, L_wet]`."""
        bgeom = self.bank_geometries[(section_id, stage_id)]
        L_riv = bgeom.wetted_width_m
        bp = self.bathymetry_profiles_df
        grp = bp[
            (bp["section_id"] == section_id)
            & (bp["session_id"] == stage_id)
            & np.isclose(bp["bin_width_m"], 1.0)
        ].sort_values("bin_idx")

        centers = grp["y_center_m"].to_numpy(dtype=np.float64)
        n_contrib = grp["n_transects"].to_numpy(dtype=np.int64)
        h_mean = grp["depth_measured_mean_m"].to_numpy(dtype=np.float64)

        obs_idx = np.where((n_contrib >= 2) & np.isfinite(h_mean))[0]
        if obs_idx.size == 0:
            obs_idx = np.where((n_contrib >= 1) & np.isfinite(h_mean))[0]

        h_first = float(h_mean[obs_idx[0]])
        h_last = float(h_mean[obs_idx[-1]])
        h_bank_r = 0.0 if bgeom.right_edge_method != "Vertical" else h_first
        h_bank_l = 0.0 if bgeom.left_edge_method != "Vertical" else h_last

        y_knots = np.concatenate([[0.0], centers[obs_idx], [L_riv]])
        h_knots = np.concatenate([[h_bank_r], h_mean[obs_idx], [h_bank_l]])
        y_u, u_idx = np.unique(y_knots, return_index=True)
        h_u = h_knots[u_idx]

        y_fine = np.linspace(0.0, L_riv, n_fine, dtype=np.float64)
        h_fine = np.interp(y_fine, y_u, h_u)
        return y_fine, h_fine

    def compute_depth_components(
        self, section_id: str, stage_id: str, h_min_m: float
    ) -> list[ConnectedDepthComponent]:
        """Return all connected transverse intervals where `h(y) >= h_min_m` (Section 8.3).

        Never bridges disconnected components across inadmissible shallow interior barriers.
        """
        y_fine, h_fine = self.get_bathymetry_fine_grid(section_id, stage_id, n_fine=2001)
        accessible = h_fine >= float(h_min_m)
        if not np.any(accessible):
            return []

        padded = np.concatenate([[False], accessible, [False]])
        starts = np.where(padded[1:] & (~padded[:-1]))[0]
        ends = np.where((~padded[1:]) & padded[:-1])[0] - 1
        lengths = y_fine[ends] - y_fine[starts]
        best_k = int(np.argmax(lengths))

        comps: list[ConnectedDepthComponent] = []
        for k in range(starts.size):
            y0 = float(y_fine[starts[k]])
            y1 = float(y_fine[ends[k]])
            comps.append(
                ConnectedDepthComponent(
                    component_index=k,
                    y_min_m=y0,
                    y_max_m=y1,
                    width_m=y1 - y0,
                    is_selected_primary=(k == best_k),
                )
            )
        return comps

    def _build_all_reconstructions(self) -> dict[tuple[str, str], dict[str, ReconstructedScenario]]:
        """Build exact Phase 2B knot profiles plus Phase 3 extended clearances and depths."""
        power_exps = [float(p) for p in self.config.accessibility["bank_continuation_exponents"]]
        clearances = [float(d) for d in self.config.accessibility["bank_clearances_m"]]
        min_depths = [float(h) for h in self.config.accessibility["minimum_depths_m"]]
        interp: InterpolationMethod = "pchip"

        out: dict[tuple[str, str], dict[str, ReconstructedScenario]] = {}
        for (sec_id, stg_id), bgeom in sorted(self.bank_geometries.items()):
            y_obs, u_obs = self.get_observed_knots(sec_id, stg_id)
            nav_depth_rows: list[dict[str, Any]] = []
            for h_min in min_depths:
                comps = self.compute_depth_components(sec_id, stg_id, h_min)
                primary = next((c for c in comps if c.is_selected_primary), None)
                if primary is not None and primary.width_m > 0.0:
                    nav_depth_rows.append(
                        {
                            "h_min_m": h_min,
                            "has_accessible_domain": True,
                            "y_nav_min_m": primary.y_min_m,
                            "y_nav_max_m": primary.y_max_m,
                        }
                    )

            scen_list = build_session_reconstructions(
                section_id=sec_id,
                session_id=stg_id,
                y_obs=y_obs,
                u_obs=u_obs,
                wetted_width_m=bgeom.wetted_width_m,
                power_exponents=power_exps,
                clearances_m=[],  # Add clearances explicitly below with uniform naming
                nav_depth_rows=nav_depth_rows,
                interpolation=interp,
            )
            scen_map = {sc.scenario_id: sc for sc in scen_list}
            e3 = scen_map["E3_smooth_hermite"]
            L_wet = bgeom.wetted_width_m
            y_a = float(y_obs[0])
            y_b = float(y_obs[-1])

            for d_val in clearances:
                if d_val <= 0.0:
                    continue
                if 2.0 * d_val >= L_wet - 5.0:
                    continue
                y0 = float(d_val)
                y1 = L_wet - float(d_val)
                fl_d = RestrictedLongitudinalFlow(e3.flow, y_min=y0, y_max=y1)
                cid = f"E4_clearance_{d_val:.2f}m"
                sc_d = ReconstructedScenario(
                    section_id=sec_id,
                    session_id=stg_id,
                    scenario_id=cid,
                    family="E4_clearance",
                    description=f"Restricted navigable domain with symmetrical {d_val:.2f} m bank clearance",
                    flow=fl_d,
                    wetted_width_m=L_wet,
                    navigable_y_min_m=y0,
                    navigable_y_max_m=y1,
                    navigable_width_m=y1 - y0,
                    observed_y_min_m=y_a,
                    observed_y_max_m=y_b,
                    observed_width_m=y_b - y_a,
                    right_extrapolated_width_m=max(0.0, y_a - y0),
                    left_extrapolated_width_m=max(0.0, y1 - y_b),
                    parameters={
                        "clearance_right_m": d_val,
                        "clearance_left_m": d_val,
                        "base_profile": "E3_smooth_hermite",
                    },
                )
                scen_map[cid] = sc_d
                # Also expose Phase 2B 1-decimal alias if applicable (e.g., E4_clearance_2.0m)
                if abs(d_val * 10.0 - round(d_val * 10.0)) <= 1e-9:
                    scen_map[f"E4_clearance_{d_val:.1f}m"] = sc_d

            out[(sec_id, stg_id)] = scen_map
        return out

    def get_scenario(self, section_id: str, stage_id: str, scenario_name: str) -> ReconstructedScenario:
        cid = self.config.resolve_reconstruction_id(scenario_name)
        return self.scenarios[(section_id, stage_id)][cid]

    def get_shared_shape_parameters(
        self,
        section_id: str,
        *,
        comparison_mode: str = "shape_only_matched_U",
        stage_subset: str = "all_stable_stages",
    ) -> tuple[float, float]:
        """Return exact unrounded Phase 2B `(shared_a, shared_b)` exponents."""
        df = self.shared_shape_df
        sub = df[
            (df["section_id"] == section_id)
            & (df["stage_subset"] == stage_subset)
            & (df["comparison_mode"] == comparison_mode)
        ]
        if sub.empty:
            raise KeyError(
                f"No shared-shape parameters for ({section_id}, {stage_subset}, {comparison_mode})."
            )
        row = sub.iloc[0]
        return float(row["shared_a"]), float(row["shared_b"])

    def get_stage_analytical_fits(self, section_id: str, stage_id: str) -> StageAnalyticalFitSet:
        """Load matched-U and best-fit analytical model parameters for `(section_id, stage_id)`."""
        af = self.analytical_fits_df
        sub = af[
            (af["section_id"] == section_id)
            & (af["session_id"] == stage_id)
            & (af["weighting"] == "equal_bin_weights")
        ]
        if sub.empty:
            raise KeyError(f"Missing analytical fits for ({section_id}, {stage_id}).")

        def _row(model_id: str, comp_mode: str) -> pd.Series:
            m = sub[(sub["model_id"] == model_id) & (sub["comparison_mode"] == comp_mode)]
            if m.empty:
                raise KeyError(f"Missing fit ({section_id}, {stage_id}, {model_id}, {comp_mode}).")
            return m.iloc[0]

        r_m1_match = _row("M1_uniform", "shape_only_matched_U")
        r_m1_best = _row("M1_uniform", "best_fit_scale")
        r_m2_best = _row("M2_parabolic", "best_fit_scale")
        r_m3_match = _row("M3_generalized", "shape_only_matched_U")
        r_m3_best = _row("M3_generalized", "best_fit_scale_and_shape")
        r_m3b_match = _row("M3b_asymmetric_beta", "shape_only_matched_U")
        r_m3b_best = _row("M3b_asymmetric_beta", "best_fit_scale_and_shape")

        sh_a_match, sh_b_match = self.get_shared_shape_parameters(
            section_id, comparison_mode="shape_only_matched_U"
        )
        sh_a_best, sh_b_best = self.get_shared_shape_parameters(
            section_id, comparison_mode="best_fit_scale_and_shape"
        )

        # Compute exact best-fit least-squares scale U for M3c on the well-supported observed bins
        y_obs, u_obs = self.get_observed_knots(section_id, stage_id)
        L_wet = self.bank_geometries[(section_id, stage_id)].wetted_width_m
        Y_obs = np.clip(y_obs / L_wet, 1e-12, 1.0 - 1e-12)
        from scipy.special import betaln

        log_beta = float(betaln(sh_a_best + 1.0, sh_b_best + 1.0))
        basis = np.exp(sh_a_best * np.log(Y_obs) + sh_b_best * np.log(1.0 - Y_obs) - log_beta)
        denom = float(np.dot(basis, basis))
        m3c_best_U = float(np.dot(basis, u_obs) / denom) if denom > 0.0 else float(r_m1_match["reference_empirical_U_m_s"])

        return StageAnalyticalFitSet(
            section_id=section_id,
            stage_id=stage_id,
            empirical_e1_mean_U_m_s=float(r_m1_match["reference_empirical_U_m_s"]),
            m3_matched_p=float(r_m3_match["exponent_p"]),
            m3b_matched_a=float(r_m3b_match["exponent_a"]),
            m3b_matched_b=float(r_m3b_match["exponent_b"]),
            m3c_matched_a=sh_a_match,
            m3c_matched_b=sh_b_match,
            m1_best_U_m_s=float(r_m1_best["model_mean_U_m_s"]),
            m2_best_U_m_s=float(r_m2_best["model_mean_U_m_s"]),
            m3_best_U_m_s=float(r_m3_best["model_mean_U_m_s"]),
            m3_best_p=float(r_m3_best["exponent_p"]),
            m3b_best_U_m_s=float(r_m3b_best["model_mean_U_m_s"]),
            m3b_best_a=float(r_m3b_best["exponent_a"]),
            m3b_best_b=float(r_m3b_best["exponent_b"]),
            m3c_best_U_m_s=m3c_best_U,
            m3c_best_a=sh_a_best,
            m3c_best_b=sh_b_best,
        )

    def get_reported_discharge(self, section_id: str, stage_id: str) -> float:
        sub = self.session_summary_df[
            (self.session_summary_df["section_id"] == section_id)
            & (self.session_summary_df["session_id"] == stage_id)
        ]
        if sub.empty:
            return math.nan
        return float(sub.iloc[0]["reported_discharge_m3_s"])

    def load_bootstrap_replicates(
        self,
        section_id: str,
        stage_id: str,
        *,
        block_size: int = 2,
        n_replicates: int = 1000,
        seed: int | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.float64], str]:
        """Return `(y_centers_m, well_supported_mask, boot_ux_matrix, source_tag)` (Section 9.1).

        - If `block_size == 1` and `n_replicates <= 1000` and `seed` matches the Phase 2B config,
          loads directly from `outputs/phase2/uncertainty/bootstrap_profiles.nc`.
        - Otherwise (e.g., `block_size == 2` primary chronological block bootstrap, or custom seed),
          regenerates complete-profile bootstrap replicates from chronologically sorted transects
          in `transect_binned_profiles.parquet` via the validated Phase 2B resampler.
        """
        mp_g = (
            self.mean_profiles_df[
                (self.mean_profiles_df["section_id"] == section_id)
                & (self.mean_profiles_df["session_id"] == stage_id)
                & (self.mean_profiles_df["representation"] == "upper_025_075")
                & np.isclose(self.mean_profiles_df["bin_width_m"], 1.0)
            ]
            .sort_values("bin_idx")
            .reset_index(drop=True)
        )
        n_bins = len(mp_g)
        y_centers = mp_g["y_center_m"].to_numpy(dtype=np.float64)
        well_mask = mp_g["well_supported"].to_numpy(dtype=np.bool_)

        nc_path = self.config.phase2_dir / "uncertainty" / "bootstrap_profiles.nc"
        if block_size == 1 and seed is None and nc_path.is_file() and n_replicates <= 1000:
            with netcdf_file(str(nc_path), "r", mmap=False) as nc:
                gid_raw = nc.variables["group_id"].data
                group_labels = [
                    b"".join(row).decode("ascii", errors="ignore").strip() for row in gid_raw
                ]
                target = f"{section_id}_{stage_id}"
                if target in group_labels:
                    g_idx = group_labels.index(target)
                    bux = np.array(
                        nc.variables["u_x_bootstrap"].data[g_idx, :n_replicates, :n_bins],
                        dtype=np.float64,
                        copy=True,
                    )
                    return y_centers, well_mask, bux, "phase2b_bootstrap_profiles_nc_block1"

        # Regenerate using validated chronological transect-block resampler (Section 9.1)
        tb = self.transect_binned_df
        tb_g = tb[
            (tb["section_id"] == section_id)
            & (tb["session_id"] == stage_id)
            & (tb["representation"] == "upper_025_075")
            & np.isclose(tb["bin_width_m"], 1.0)
        ]
        tr_ids, _ = sort_transect_ids_chronologically(tb_g)
        tr_idx_map = {tid: idx for idx, tid in enumerate(tr_ids)}
        ux_mat = np.full((len(tr_ids), n_bins), math.nan, dtype=np.float64)
        for row in tb_g.to_dict("records"):
            i = tr_idx_map[str(row["transect_id"])]
            b = int(row["bin_idx"])
            if 0 <= b < n_bins:
                ux_mat[i, b] = float(row["u_x_median_m_s"])

        groups_sorted = sorted(self.bank_geometries.keys())
        g_idx = groups_sorted.index((section_id, stage_id))
        base_seed = int(self.config.uncertainty["random_seed"]) if seed is None else int(seed)
        eff_seed = base_seed + 101 * (g_idx + 1) + (7 if block_size == 2 else (0 if block_size == 1 else 19 * block_size))

        boot = bootstrap_transect_profiles(
            ux_mat,
            n_replicates=n_replicates,
            confidence_level=0.95,
            seed=eff_seed,
            block_size=block_size,
        )
        return (
            y_centers,
            well_mask,
            boot["boot_ux"],
            f"phase2b_chronological_resampler_block{block_size}_seed{eff_seed}",
        )

