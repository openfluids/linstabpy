# SPDX-License-Identifier: GPL-3.0-only
"""Lenient schema checks for fully merged YAML case dictionaries."""

from __future__ import annotations

from collections.abc import Iterable
from difflib import get_close_matches
from typing import Any

from .defaults import REMOVED_DISSIPATION_KEYS, RESOLVENT_SIGN_CONVENTIONS


class ConfigValidationError(ValueError):
    pass


# Nested blocks plus the Martini mesh keys that generated-mesh cases still
# keep at the top level. Flat Song keys stay until that driver has a wrapper.
TOP_LEVEL_ALLOWED = frozenset(
    {
        "paths",
        "physics",
        "numerics",
        "analysis",
        "preprocess",
        "bc",
        "solver",
        "logging",
        "cases",
        "schema_version",
        "fd_order",
        "alpha_filter",
        "assembly_backend",
        "n_modes",
        "model",
        "nx",
        "ny",
        "x_periodicity",
        "sponge",
        "y_symmetry",
        "Re",
        "Ma",
        "Pr",
        "kappa",
        "T_0",
        "omega",
        "forcing_zero_vars",
        "St",
        "m",
        "omega_target",
        "ncv",
        "beta",
        "dx",
        "x_min_factor",
        "x_max_base",
        "y_i",
        "y_max",
        "kx",
        "xrange",
        "yrange",
        "Lx",
        "Ly",
        "coarsen",
        "x_cavity_start",
        "L_cavity",
        "mask_x_left",
        "mask_x_right",
        "deform",
        "omega_shift_fallback",
        "use_omega_shift_fallback",
        "conformal_scale",
        "y_stretch_yi",
        "temporal_targets",
        "temporal_quotas",
        "alpha_temp",
        "n_periods",
        "dedupe_tol",
        "spatial_omega_imag_shift",
        "run_temporal",
        "run_spatial",
        "n_modes_stability",
        "stability_search_extra_modes",
        "n_modes_resolvent",
        "run_stability",
        "run_resolvent",
        "stride_ksi",
        "stride_eta",
        "penalty",
        "baseflow_input",
        "baseflow_preprocess",
        # Flat Martini example keys (standalone drivers). floquet_shift is Ex. 3's
        # counterpart of numerics.floquet_shift in driver/run.py ("continuum" |
        # "matlab_parity"); zero_dmudT (Ex. 4) and zero_dmudT_martini_parity (Ex. 1)
        # zero dmu/dT after sutherland_air for LinStab2D 2-D parity; bc_mask_layout
        # (Ex. 2) is the observation-mask layout ("kron" | "tile"). matlab_parity_dmudt
        # (axy model) omits the mu'(T) T' terms that LinStab2D omits.
        "floquet_shift",
        "zero_dmudT",
        "zero_dmudT_martini_parity",
        "matlab_parity_dmudt",
        "bc_mask_layout",
    }
)

_ALLOWED_FD_ORDERS = frozenset({2, 4, 6, 8})

# Normalized `floquet_shift` keys accepted by
# `operators.assembly._resolve_floquet_shift_mode` (lowercased, `-` -> `_`).
_ALLOWED_FLOQUET_SHIFT_KEYS = frozenset(
    {"matlab", "matlab_parity", "parity", "linstab2d", "continuum", "correct", "physics"}
)

_INT_FIELDS = frozenset(
    {
        "n_modes",
        "ncv",
        "nx",
        "ny",
        "m",
        "coarsen",
        "n_periods",
        "n_modes_stability",
        "stability_search_extra_modes",
        "n_modes_resolvent",
        "stride_ksi",
        "stride_eta",
    }
)

_NUMERIC_FIELDS = frozenset(
    {
        "Re",
        "Ma",
        "Pr",
        "kappa",
        "T_0",
        "St",
        "beta",
        "omega",
        "dx",
        "kx",
        "Lx",
        "Ly",
        "x_max_base",
        "x_min_factor",
        "y_i",
        "y_max",
        "penalty",
        "alpha_temp",
        "dedupe_tol",
        "conformal_scale",
        "y_stretch_yi",
        "omega_shift_fallback",
        "spatial_omega_imag_shift",
    }
)

_BOOL_FIELDS = frozenset(
    {
        "zero_dmudT",
        "zero_dmudT_martini_parity",
        "matlab_parity_dmudt",
        "x_periodicity",
        "y_symmetry",
        "run_temporal",
        "run_spatial",
        "run_stability",
        "run_resolvent",
        "use_omega_shift_fallback",
    }
)

_STRING_FIELDS = frozenset(
    {
        "model",
        "bc_mask_layout",
        "assembly_backend",
        "schema_version",
    }
)


def validate_config(cfg: dict, *, source: str | None = None) -> None:
    """Validate known config hazards without requiring any optional fields."""
    violations: list[str] = []

    for key in cfg:
        if key in REMOVED_DISSIPATION_KEYS:
            violations.append(
                f"top-level key {key!r} is no longer read; set the strength in "
                "numerics.operator_dissipation (enabled, epsilon, apply_to_resolvent)"
            )
        elif key not in TOP_LEVEL_ALLOWED:
            hint = ""
            if isinstance(key, str):
                match = get_close_matches(key, sorted(TOP_LEVEL_ALLOWED), n=1, cutoff=0.6)
                if match:
                    hint = f"; did you mean {match[0]!r}?"
            violations.append(f"unknown top-level key {key!r} (possible typo{hint})")

    for path, value in _iter_fd_order_values(cfg):
        if isinstance(value, bool) or not isinstance(value, int) or value not in _ALLOWED_FD_ORDERS:
            allowed = ", ".join(str(order) for order in sorted(_ALLOWED_FD_ORDERS))
            violations.append(f"{path} = {value!r} (allowed: {allowed})")

    for path, value in _iter_floquet_shift_values(cfg):
        if not isinstance(value, str):
            violations.append(
                f"{path} = {value!r} (expected str, one of 'matlab_parity' or 'continuum')"
            )
        elif value.strip().lower().replace("-", "_") not in _ALLOWED_FLOQUET_SHIFT_KEYS:
            violations.append(
                f"{path} = {value!r} (unknown mode; expected 'matlab_parity' or 'continuum')"
            )

    solver = cfg.get("solver")
    if isinstance(solver, dict) and "resolvent_sign_convention" in solver:
        value = solver["resolvent_sign_convention"]
        if value not in RESOLVENT_SIGN_CONVENTIONS:
            violations.append(
                f"solver.resolvent_sign_convention = {value!r} "
                f"(allowed: {', '.join(RESOLVENT_SIGN_CONVENTIONS)})"
            )

    logging_cfg = cfg.get("logging")
    if logging_cfg is not None:
        if not isinstance(logging_cfg, dict):
            violations.append(f"logging: expected mapping, got {type(logging_cfg).__name__}")
        else:
            for key in logging_cfg:
                if key != "stage_heartbeat_seconds":
                    violations.append(
                        f"unknown key logging.{key} (allowed: stage_heartbeat_seconds)"
                    )
            beat = logging_cfg.get("stage_heartbeat_seconds")
            if beat is not None and (isinstance(beat, bool) or not isinstance(beat, (int, float))):
                violations.append(
                    f"logging.stage_heartbeat_seconds: expected int or float, got {type(beat).__name__}"
                )

    for key in sorted(_INT_FIELDS & cfg.keys()):
        value = cfg[key]
        if isinstance(value, bool):
            violations.append(f"{key}: expected int, got bool")
        elif not isinstance(value, int):
            violations.append(f"{key}: expected int, got {type(value).__name__}")

    for key in sorted(_NUMERIC_FIELDS & cfg.keys()):
        value = cfg[key]
        if isinstance(value, bool):
            violations.append(f"{key}: expected int or float, got bool")
        elif not isinstance(value, (int, float)):
            violations.append(f"{key}: expected int or float, got {type(value).__name__}")

    for key in sorted(_BOOL_FIELDS & cfg.keys()):
        value = cfg[key]
        if not isinstance(value, bool):
            violations.append(f"{key}: expected bool, got {type(value).__name__}")

    for key in sorted(_STRING_FIELDS & cfg.keys()):
        value = cfg[key]
        if not isinstance(value, str):
            violations.append(f"{key}: expected str, got {type(value).__name__}")

    if violations:
        prefix = f"{source}: " if source else ""
        raise ConfigValidationError(prefix + "; ".join(violations))


# Top-level keys that the example scripts read from their own YAML files but
# the linstabpy command does not. Each maps to the nested key it reads.
_SCRIPT_ONLY_KEYS = {
    "Re": "physics.Re",
    "Ma": "physics.Ma",
    "Pr": "physics.Pr",
    "kappa": "physics.kappa",
    "T_0": "physics.T_0",
    "sponge": "physics.sponge",
    "fd_order": "numerics.fd_order",
    "alpha_filter": "numerics.alpha_filter",
    "beta": "numerics.beta",
    "kx": "numerics.beta",
    "stride_ksi": "numerics.stride_ksi",
    "stride_eta": "numerics.stride_eta",
    "penalty": "bc.penalty",
    "St": "analysis.St",
    "omega_target": "analysis.omega_target",
    "run_stability": "analysis.run_stability",
    "run_resolvent": "analysis.run_resolvent",
    "n_modes_stability": "analysis.n_modes_stability",
    "n_modes_resolvent": "analysis.n_modes_resolvent",
    "n_modes": "analysis.n_modes_stability or analysis.n_modes_resolvent",
    "ncv": "solver.eigen.ncv",
}


def check_cli_ignored_keys(cfg: dict, *, source: str | None = None) -> None:
    """Refuse top-level keys that the linstabpy command would ignore.

    ``validate_config`` accepts these keys because the example scripts read
    them from their own YAML files. The command reads only the nested
    equivalent, so a case with ``beta: 19.2`` at the top level would run at
    beta = 0 without a message.

    Raises
    ------
    ConfigValidationError
        If ``cfg`` sets a top-level key listed in ``_SCRIPT_ONLY_KEYS``.
        The message names the nested key to use.
    """
    flat = [f"{key!r} (use {_SCRIPT_ONLY_KEYS[key]})" for key in _SCRIPT_ONLY_KEYS if key in cfg]
    if flat:
        prefix = f"{source}: " if source else ""
        raise ConfigValidationError(
            f"{prefix}top-level {', '.join(flat)} is not read by the linstabpy command; "
            "set the value under the nested key"
        )


# Keys that the linstabpy command, or a shipped example script, reads inside
# each block. Blocks below ``solver`` share one vocabulary, because the eigen,
# linsolve and resolvent sections accept most of the same options.
# ``preprocess.shock`` is not listed and is not checked.
_NESTED_KEYS: dict[str, frozenset[str]] = {
    "paths": frozenset({"case_dir", "case_inputs_mat", "fields", "output_npz"}),
    "physics": frozenset(
        {
            "Re", "Ma", "Pr", "kappa", "T_0", "zero_spanwise", "sponge",
            "use_matlab_sponge_aux", "zero_mu_t_derivs",
        }
    ),
    "physics.sponge": frozenset(
        {
            "enabled", "preset", "type", "pts_dir", "amp_dir", "width_dir",
            "width_frac_dir", "profile", "power", "steepness", "blend",
        }
    ),
    "numerics": frozenset(
        {
            "stride_ksi", "stride_eta", "fd_order", "beta", "floquet_shift",
            "alpha_filter", "operator_dissipation",
        }
    ),
    "numerics.operator_dissipation": frozenset(
        {
            "enabled", "epsilon", "order_diss", "apply_to_stability", "apply_to_resolvent",
            "transition_fraction", "endpoint_exponent", "interior_value",
        }
    ),
    "analysis": frozenset(
        {
            "ratio_uinf", "ratio_l", "St", "omega_target", "stability_acceptance",
            "n_modes_stability", "n_modes_resolvent", "run_stability", "run_resolvent",
            "use_raw_eigs", "skip_band_marking",
        }
    ),
    "analysis.omega_target": frozenset({"real", "imag"}),
    "analysis.stability_acceptance": frozenset(
        {
            "postcheck_rel_max", "target_distance_max", "conjugate_aware",
            "omega_real_abs_max", "frequency_abs_max", "omega_abs_max",
            "omega_imag_abs_max", "growth_abs_max", "sigma_abs_max",
        }
    ),
    "preprocess": frozenset({"enabled", "shock", "sponge", "filter"}),
    "preprocess.sponge": frozenset({"scale", "boundary"}),
    "preprocess.sponge.boundary": frozenset({"enabled", "mode", "points", "amplitudes"}),
    "preprocess.filter": frozenset(
        {
            "enabled", "passes", "fields", "directions", "eta_min_index", "eta_max_index",
        }
    ),
    "bc": frozenset({"penalty", "recipe"}),
    "bc.recipe[]": frozenset(
        {"type", "borders", "variables", "exclude_corners", "curvilinear_normals"}
    ),
}  # fmt: skip


def unknown_nested_keys(cfg: dict) -> list[str]:
    """Return one message for each nested key that nothing reads.

    ``validate_config`` refuses unknown top-level keys. A misspelled nested
    key, such as ``physics.Macch``, leaves the default in use. The linstabpy
    command prints these messages as warnings before the run.
    """
    messages: list[str] = []

    def visit(value: Any, path: str) -> None:
        if isinstance(value, list):
            for item in value:
                visit(item, f"{path}[]")
            return
        allowed = _NESTED_KEYS.get(path)
        if not isinstance(value, dict) or allowed is None:
            return
        for key, item in value.items():
            if key in allowed:
                visit(item, f"{path}.{key}")
                continue
            match = get_close_matches(str(key), sorted(allowed), n=1, cutoff=0.6)
            hint = f"; did you mean {match[0]!r}?" if match else ""
            messages.append(f"unknown key {path}.{key} is not read{hint}")

    for block, value in cfg.items():
        visit(value, str(block))
    return messages


def _iter_fd_order_values(value: Any, path: str = "") -> Iterable[tuple[str, Any]]:
    if isinstance(value, dict):
        for key, item in value.items():
            item_path = f"{path}.{key}" if path else str(key)
            if key == "fd_order":
                yield item_path, item
            yield from _iter_fd_order_values(item, item_path)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _iter_fd_order_values(item, f"{path}[{index}]")


def _iter_floquet_shift_values(value: Any, path: str = "") -> Iterable[tuple[str, Any]]:
    if isinstance(value, dict):
        for key, item in value.items():
            item_path = f"{path}.{key}" if path else str(key)
            if key == "floquet_shift":
                yield item_path, item
            yield from _iter_floquet_shift_values(item, item_path)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _iter_floquet_shift_values(item, f"{path}[{index}]")
