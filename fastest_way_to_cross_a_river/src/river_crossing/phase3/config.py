"""Configuration loader and execution-mode scaling (`quick`, `standard`, `extended`) for Phase 3."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib
from typing import Any, Literal

ExecutionMode = Literal["quick", "standard", "extended"]


@dataclass(frozen=True)
class Phase3Config:
    """Centralized configuration for Phase 3 and Phase 3E numerical experiments."""

    raw_dict: dict[str, Any]
    project_root: Path
    toml_path: Path
    mode: ExecutionMode = "standard"

    @classmethod
    def from_toml(
        cls,
        toml_path: Path | str | None = None,
        mode: ExecutionMode = "standard",
    ) -> Phase3Config:
        if mode not in ("quick", "standard", "extended"):
            raise ValueError(f"mode must be 'quick', 'standard', or 'extended', got '{mode}'.")
        if toml_path is None:
            root = Path(__file__).resolve().parents[3]
            resolved_path = root / "config" / "phase3.toml"
        else:
            resolved_path = Path(toml_path).resolve()
            root = resolved_path.parent.parent
        with open(resolved_path, "rb") as f:
            data = tomllib.load(f)
        return cls(
            raw_dict=data,
            project_root=root,
            toml_path=resolved_path,
            mode=mode,
        )

    @property
    def phase2_dir(self) -> Path:
        return self.project_root / "outputs" / "phase2"

    @property
    def phase3_dir(self) -> Path:
        return self.project_root / "outputs" / "phase3"

    @property
    def figures_dir(self) -> Path:
        return self.phase3_dir / "figures"

    @property
    def reference(self) -> dict[str, Any]:
        return dict(self.raw_dict["reference"])

    @property
    def empirical(self) -> dict[str, Any]:
        return dict(self.raw_dict["empirical"])

    @property
    def analytical(self) -> dict[str, Any]:
        return dict(self.raw_dict["analytical"])

    @property
    def accessibility(self) -> dict[str, Any]:
        return dict(self.raw_dict["accessibility"])

    @property
    def uncertainty(self) -> dict[str, Any]:
        return dict(self.raw_dict["uncertainty"])

    @property
    def maneuverability(self) -> dict[str, Any]:
        return dict(self.raw_dict["maneuverability"])

    @property
    def vortical(self) -> dict[str, Any]:
        return dict(self.raw_dict["vortical"])

    @property
    def shooting(self) -> dict[str, Any]:
        return dict(self.raw_dict["shooting"])

    @property
    def hjb(self) -> dict[str, Any]:
        return dict(self.raw_dict["hjb"])

    @property
    def dynamics(self) -> dict[str, Any]:
        return dict(self.raw_dict["dynamics"])

    @property
    def numerics(self) -> dict[str, Any]:
        return dict(self.raw_dict["numerics"])

    @property
    def output(self) -> dict[str, Any]:
        return dict(self.raw_dict["output"])

    def resolve_reconstruction_id(self, name: str) -> str:
        """Map config alias (e.g. 'E0_observed_only') to Phase 2B scenario_id ('E0_measured_only')."""
        smap = self.empirical.get("scenario_map", {})
        if name in smap:
            return str(smap[name])
        short_map = {
            "E0": "E0_measured_only",
            "E1": "E1_linear_bank_zero",
            "E3": "E3_smooth_hermite",
        }
        return short_map.get(name, name)

    def effective_bootstrap_replicates(self) -> int:
        if self.mode == "quick":
            return int(self.uncertainty.get("pilot_replicates", 50))
        return int(self.uncertainty.get("bootstrap_replicates", 1000))

    def effective_trajectory_replicates(self) -> int:
        if self.mode == "quick":
            return min(25, int(self.uncertainty.get("trajectory_replicates", 100)))
        return int(self.uncertainty.get("trajectory_replicates", 100))

    def effective_exponent_step(self) -> float:
        base = float(self.analytical.get("exponent_step", 0.05))
        if self.mode == "quick":
            return max(base, 0.20)
        return base

    def effective_beta_step(self) -> float:
        base = float(self.analytical.get("beta_step", 0.02))
        if self.mode == "quick":
            return max(base, 0.05)
        return base

    def effective_hjb_levels(self) -> list[tuple[float, int]]:
        spacings = [float(h) for h in self.hjb["grid_spacings"]]
        headings = [int(m) for m in self.hjb["heading_samples"]]
        pairs = list(zip(spacings, headings))
        if self.mode == "quick":
            return pairs[:2]
        if self.mode == "standard":
            return pairs[:3]
        return pairs

    def effective_hjb_finest_for_selected(self) -> tuple[float, int]:
        spacings = [float(h) for h in self.hjb["grid_spacings"]]
        headings = [int(m) for m in self.hjb["heading_samples"]]
        if self.mode == "quick":
            return (spacings[min(1, len(spacings) - 1)], headings[min(1, len(headings) - 1)])
        return (spacings[-1], headings[-1])

