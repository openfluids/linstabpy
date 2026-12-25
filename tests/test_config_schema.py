# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

from pathlib import Path

import pytest

from linstabpy.config import ConfigValidationError, validate_config
from linstabpy.config.schema import TOP_LEVEL_ALLOWED, unknown_nested_keys
from linstabpy.utils.yaml_io import load_config


def test_valid_config_passes() -> None:
    cfg = {"numerics": {"fd_order": 6}, "Re": 1e5, "n_modes": 10}

    assert validate_config(cfg) is None


def test_aggregates_all_errors_in_one_message() -> None:
    cfg = {"numerics": {"fd_order": 5}, "Rey": 1.0, "n_modes": "ten"}

    with pytest.raises(ConfigValidationError) as exc_info:
        validate_config(cfg)

    msg = str(exc_info.value)
    assert "fd_order" in msg
    assert "Rey" in msg
    assert "n_modes" in msg


@pytest.mark.parametrize("fd_order", [1, 3, 5, 7])
def test_fd_order_enum_rejects_odd(fd_order: int) -> None:
    with pytest.raises(ConfigValidationError):
        validate_config({"fd_order": fd_order})


@pytest.mark.parametrize("fd_order", [2, 4, 6, 8])
def test_fd_order_enum_accepts_valid(fd_order: int) -> None:
    assert validate_config({"fd_order": fd_order}) is None


def test_fd_order_checked_recursively() -> None:
    cfg = {
        "solver": {
            "eigen": {
                "numerics": {
                    "fd_order": 5,
                },
            },
        },
    }

    with pytest.raises(ConfigValidationError) as exc_info:
        validate_config(cfg)

    assert "solver.eigen.numerics.fd_order" in str(exc_info.value)


def test_unknown_top_level_key_rejected_with_name() -> None:
    cfg = {"Rey": 1.0, "foo_bar": 2.0}

    with pytest.raises(ConfigValidationError) as exc_info:
        validate_config(cfg)

    msg = str(exc_info.value)
    assert "Rey" in msg
    assert "foo_bar" in msg


def test_bool_not_accepted_for_int_field() -> None:
    with pytest.raises(ConfigValidationError) as exc_info:
        validate_config({"n_modes": True})

    assert "expected int, got bool" in str(exc_info.value)


def test_schema_rejects_wrong_python_types_for_known_fields() -> None:
    with pytest.raises(ConfigValidationError, match="expected int or float, got bool"):
        validate_config({"Re": True})
    with pytest.raises(ConfigValidationError, match="expected int or float, got str"):
        validate_config({"Re": "fast"})
    with pytest.raises(ConfigValidationError, match="expected bool, got int"):
        validate_config({"x_periodicity": 1})
    with pytest.raises(ConfigValidationError, match="expected str, got int"):
        validate_config({"model": 2})


def test_driver_rejects_malformed_config_before_case_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    try:
        _DRIVER_RUN_MODULE = importlib.import_module("linstabpy.driver.run")
    except ModuleNotFoundError as exc:
        pytest.skip(f"driver.run needs PETSc/mpi4py: {exc}")

    config_path = tmp_path / "malformed_absurd_grid.yaml"
    config_path.write_text(
        """
        nx: 200000
        ny: 200000
        numerics:
          fd_order: 5
        """,
        encoding="utf-8",
    )
    case_load_calls = 0

    def fail_if_case_load_reached(*args: object, **kwargs: object) -> None:
        nonlocal case_load_calls
        case_load_calls += 1
        raise AssertionError("case loading should not be reached for invalid config")

    monkeypatch.setenv("LINSTABPY_CASE_CONFIG", str(config_path))
    monkeypatch.setattr(_DRIVER_RUN_MODULE, "_stage_load_case", fail_if_case_load_reached)
    monkeypatch.setattr(_DRIVER_RUN_MODULE, "_log", lambda message: None)

    with pytest.raises(ConfigValidationError) as exc_info:
        _DRIVER_RUN_MODULE.run()

    assert str(config_path) in str(exc_info.value)
    assert "numerics.fd_order" in str(exc_info.value)
    assert case_load_calls == 0


def test_campaign_leftover_keys_are_rejected() -> None:
    with pytest.raises(ConfigValidationError, match="defaults"):
        validate_config({"defaults": {}})
    with pytest.raises(ConfigValidationError, match="mumps_ordering"):
        validate_config({"mumps_ordering": "metis"})


def test_no_false_positives_on_shipped_configs() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    config_paths = []
    for path in repo_root.rglob("*.yaml"):
        relative = path.relative_to(repo_root)
        if ".venv" in relative.parts:
            continue
        if relative.parts[0] not in {"examples", "configs"}:
            continue
        config_paths.append(path)
    relative_config_paths = [path.relative_to(repo_root) for path in config_paths]

    assert config_paths, "shipped YAML config sweep found no files"
    assert any(path.parts[0] == "examples" for path in relative_config_paths)

    for path in config_paths:
        config = load_config(path)
        validate_config(config, source=str(path))
        assert unknown_nested_keys(config) == [], path


def test_unknown_key_suggests_close_match() -> None:
    with pytest.raises(ConfigValidationError) as exc_info:
        validate_config({"omega_targt": 1.0})
    assert "did you mean 'omega_target'?" in str(exc_info.value)


def test_unknown_key_without_close_match_has_no_suggestion() -> None:
    with pytest.raises(ConfigValidationError) as exc_info:
        validate_config({"zzz_nope_qqq": 1.0})
    msg = str(exc_info.value)
    assert "unknown top-level key 'zzz_nope_qqq' (possible typo)" in msg
    assert "did you mean" not in msg


def test_unknown_non_string_key_does_not_crash_suggester() -> None:
    with pytest.raises(ConfigValidationError) as exc_info:
        validate_config({123: 1.0})
    assert "unknown top-level key 123 (possible typo)" in str(exc_info.value)


@pytest.mark.parametrize(
    "mode", ["matlab_parity", "continuum", "matlab", "physics", "matlab-parity"]
)
def test_floquet_shift_accepts_known_modes_nested(mode: str) -> None:
    assert validate_config({"numerics": {"floquet_shift": mode}}) is None


def test_floquet_shift_rejects_unknown_mode_nested() -> None:
    with pytest.raises(ConfigValidationError) as exc_info:
        validate_config({"numerics": {"floquet_shift": "random"}})
    msg = str(exc_info.value)
    assert "numerics.floquet_shift" in msg
    assert "matlab_parity" in msg and "continuum" in msg


def test_floquet_shift_rejects_non_string_nested() -> None:
    with pytest.raises(ConfigValidationError) as exc_info:
        validate_config({"numerics": {"floquet_shift": 123}})
    assert "numerics.floquet_shift" in str(exc_info.value)
    assert "expected str" in str(exc_info.value)


def test_floquet_shift_top_level_still_validated() -> None:
    with pytest.raises(ConfigValidationError) as exc_info:
        validate_config({"floquet_shift": 123})
    assert "floquet_shift" in str(exc_info.value)
    assert validate_config({"floquet_shift": "continuum"}) is None


@pytest.mark.parametrize(
    ("key", "nested"),
    [
        ("beta", "numerics.beta"),
        ("kx", "numerics.beta"),
        ("Re", "physics.Re"),
        ("Ma", "physics.Ma"),
        ("fd_order", "numerics.fd_order"),
        ("penalty", "bc.penalty"),
        ("run_resolvent", "analysis.run_resolvent"),
        ("n_modes_stability", "analysis.n_modes_stability"),
        ("ncv", "solver.eigen.ncv"),
    ],
)
def test_cli_refuses_top_level_key_with_nested_equivalent(key: str, nested: str) -> None:
    """The command reads the nested key only, so the flat key is refused by name."""
    from linstabpy.config.schema import check_cli_ignored_keys

    values = {"fd_order": 4, "ncv": 4, "n_modes_stability": 4, "run_resolvent": False}
    value = values.get(key, 19.2)
    validate_config({key: value})  # the example scripts read the flat key
    with pytest.raises(ConfigValidationError, match=nested.replace(".", r"\.")):
        check_cli_ignored_keys({key: value}, source="case.yaml")


def test_cli_accepts_nested_keys() -> None:
    from linstabpy.config.schema import check_cli_ignored_keys

    cfg = {
        "numerics": {"beta": 19.2, "fd_order": 4},
        "physics": {"Re": 1.0e5},
        "analysis": {"run_resolvent": False},
        "bc": {"penalty": 1.0e8},
    }
    assert check_cli_ignored_keys(cfg) is None


def test_cli_ignored_keys_are_all_allowed_top_level_keys() -> None:
    from linstabpy.config.schema import _SCRIPT_ONLY_KEYS

    assert set(_SCRIPT_ONLY_KEYS) <= TOP_LEVEL_ALLOWED


def test_logging_block_is_accepted_with_its_one_key() -> None:
    assert validate_config({"logging": {"stage_heartbeat_seconds": 5}}) is None
    with pytest.raises(ConfigValidationError, match=r"logging\.chatty"):
        validate_config({"logging": {"chatty": True}})
    with pytest.raises(ConfigValidationError, match="stage_heartbeat_seconds"):
        validate_config({"logging": {"stage_heartbeat_seconds": "often"}})
    with pytest.raises(ConfigValidationError, match="logging"):
        validate_config({"logging": 5})


def test_driver_refuses_flat_re_and_accepts_nested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The driver stops on a flat Re instead of running with the default Re."""
    pytest.importorskip("mpi4py", reason="SKIPPED: missing mpi4py")
    pytest.importorskip("petsc4py", reason="SKIPPED: missing PETSc stack")
    from linstabpy.driver.run import _stage_load_runtime_config

    case = tmp_path / "case.yaml"
    monkeypatch.setenv("LINSTABPY_CASE_CONFIG", str(case))
    case.write_text("Re: 1.0e5\n")
    with pytest.raises(ConfigValidationError, match=r"physics\.Re"):
        _stage_load_runtime_config()
    case.write_text("physics:\n  Re: 1.0e5\nlogging:\n  stage_heartbeat_seconds: 5\n")
    assert _stage_load_runtime_config().config["physics"]["Re"] == 1.0e5


def _driver_run_module():
    import importlib

    try:
        return importlib.import_module("linstabpy.driver.run")
    except ModuleNotFoundError as exc:
        pytest.skip(f"driver.run needs PETSc/mpi4py: {exc}")


def test_driver_needs_case_config_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    run_module = _driver_run_module()
    monkeypatch.delenv("LINSTABPY_CASE_CONFIG", raising=False)

    with pytest.raises(ConfigValidationError, match="LINSTABPY_CASE_CONFIG"):
        run_module.run()


def test_driver_needs_physics_re(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_module = _driver_run_module()
    config_path = tmp_path / "no_re.yaml"
    config_path.write_text("numerics:\n  fd_order: 4\n", encoding="utf-8")
    monkeypatch.setenv("LINSTABPY_CASE_CONFIG", str(config_path))
    monkeypatch.setattr(run_module, "_log", lambda message: None)

    with pytest.raises(ConfigValidationError, match=r"physics\.Re is required"):
        run_module.run()


def test_driver_refuses_matlab_sponge_without_its_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_module = _driver_run_module()
    config_path = tmp_path / "sponge_aux.yaml"
    config_path.write_text(
        "physics:\n  Re: 1000.0\n  use_matlab_sponge_aux: true\n", encoding="utf-8"
    )
    monkeypatch.setenv("LINSTABPY_CASE_CONFIG", str(config_path))
    monkeypatch.setattr(run_module, "_log", lambda message: None)

    with pytest.raises(ConfigValidationError, match=r"use_matlab_sponge_aux is true"):
        run_module.run()


@pytest.mark.parametrize(
    ("cfg", "path", "suggestion"),
    [
        ({"physics": {"Macch": 0.5}}, "physics.Macch", None),
        ({"physics": {"zero_mu_t_deriv": False}}, "physics.zero_mu_t_deriv", "zero_mu_t_derivs"),
        ({"physics": {"sponge": {"amplitude": 0.1}}}, "physics.sponge.amplitude", None),
        ({"numerics": {"fd_ordr": 6}}, "numerics.fd_ordr", "fd_order"),
        (
            {"numerics": {"operator_dissipation": {"epsilom": 0.1}}},
            "numerics.operator_dissipation.epsilom",
            "epsilon",
        ),
        ({"analysis": {"run_resolvnt": False}}, "analysis.run_resolvnt", "run_resolvent"),
        ({"bc": {"penaltyy": 1e4}}, "bc.penaltyy", "penalty"),
        ({"bc": {"recipe": [{"border": "b"}]}}, "bc.recipe[].border", "borders"),
        (
            {"preprocess": {"sponge": {"boundary": {"point": [1, 0, 0, 0]}}}},
            "preprocess.sponge.boundary.point",
            "points",
        ),
    ],
)
def test_unknown_nested_key_is_reported(cfg: dict, path: str, suggestion: str | None) -> None:
    (message,) = unknown_nested_keys(cfg)
    assert path in message
    if suggestion is not None:
        assert f"did you mean {suggestion!r}?" in message


def test_nested_check_covers_the_literal_paths_of_the_command() -> None:
    """Paths written as literals in driver/run.py for five blocks must pass the check."""
    import re

    import linstabpy

    # Read the source instead of importing it: the import needs PETSc.
    source = (Path(linstabpy.__file__).parent / "driver" / "run.py").read_text(encoding="utf-8")
    paths = set(re.findall(r'"((?:paths|physics|numerics|analysis|bc)\.[A-Za-z_0-9.]+)"', source))
    assert len(paths) > 25
    for path in paths:
        cfg: dict = {}
        node = cfg
        *parents, leaf = path.split(".")
        for name in parents:
            node = node.setdefault(name, {})
        node[leaf] = None
        assert unknown_nested_keys(cfg) == [], path


def test_command_warns_about_an_unknown_nested_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("petsc4py")
    import linstabpy.driver.run as run

    path = tmp_path / "case.yaml"
    path.write_text("physics:\n  zero_mu_t_deriv: false\n", encoding="utf-8")
    messages: list[str] = []
    monkeypatch.setenv("LINSTABPY_CASE_CONFIG", str(path))
    monkeypatch.setattr(run, "_log", messages.append)
    run._stage_load_runtime_config()
    (warning,) = [m for m in messages if m.startswith("WARNING")]
    assert "did you mean 'zero_mu_t_derivs'?" in warning


@pytest.mark.parametrize("stored_sponge", [False, True])
def test_native_sponge_damps_the_named_edge_and_warns_when_it_replaces_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stored_sponge: bool
) -> None:
    pytest.importorskip("petsc4py")
    import numpy as np

    import linstabpy.driver.run as run

    X, Y = np.meshgrid(np.linspace(0.0, 4.0, 41), np.linspace(0.0, 1.0, 21))
    one = np.ones_like(X)
    np.savez(
        tmp_path / "case.npz",
        # A packed case stores x along the first axis; the driver transposes it.
        **{"x": X.T, "y": Y.T, "rho": one.T, "u": one.T, "v": 0 * one.T, "w": 0 * one.T},
        **{"T": one.T, "sponge": 0.5 * stored_sponge * one.T},
    )
    messages: list[str] = []
    monkeypatch.setattr(run, "_log", messages.append)
    case = run._stage_load_case(
        case_dir=tmp_path / "case.npz",
        Re=100.0,
        Ma=0.3,
        Pr=0.7,
        kappa=1.4,
        T_0=300.0,
        stride_ksi=1,
        stride_eta=1,
        zero_spanwise=False,
        sponge_mat_path=None,
        prefer_matlab_sponge_aux=False,
        native_sponge_enabled=True,
        sponge_cfg={
            "enabled": True,
            "type": "smooth",
            "amp_dir": [0.0, 1.0, 0.0, 0.0],
            "width_dir": [0.0, 0.5, 0.0, 0.0],
        },
        preprocess_cfg=None,
        zero_mu_t_derivs=True,
        heartbeat_seconds=0.0,
    )
    np.testing.assert_allclose(case.sponge[case.X == 4.0], 1.0)
    assert np.all(case.sponge[case.X < 3.4] == 0.0)
    assert any("physics.sponge replaces" in m for m in messages) is stored_sponge


def test_sawtooth_case_uses_the_wall_normal_on_its_sloped_wall() -> None:
    root = Path(__file__).resolve().parents[1] / "examples" / "sawtooth"
    recipe = load_config(root / "sawtooth_evp.yaml")["bc"]["recipe"]
    (wall,) = [r for r in recipe if r["type"] == "neumann" and "b" in r["borders"]]
    assert wall["curvilinear_normals"] is True


@pytest.mark.parametrize(("line", "zeroed"), [("", False), ("  zero_mu_t_derivs: true\n", True)])
def test_driver_keeps_the_viscosity_derivatives_unless_told_otherwise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str, zeroed: bool
) -> None:
    run_module = _driver_run_module()

    class _LoadCaseReached(Exception):
        pass

    seen: dict[str, object] = {}

    def capture(**kwargs: object) -> None:
        seen.update(kwargs)
        raise _LoadCaseReached

    config_path = tmp_path / "case.yaml"
    config_path.write_text(
        f"paths:\n  case_dir: {tmp_path}\nphysics:\n  Re: 100.0\n{line}", encoding="utf-8"
    )
    messages: list[str] = []
    monkeypatch.setenv("LINSTABPY_CASE_CONFIG", str(config_path))
    monkeypatch.setenv("LINSTABPY_CASE_OUTPUT_NPZ", str(tmp_path / "out.npz"))
    monkeypatch.setattr(run_module, "_log", messages.append)
    monkeypatch.setattr(run_module, "_stage_load_case", capture)

    with pytest.raises(_LoadCaseReached):
        run_module.run()
    assert seen["zero_mu_t_derivs"] is zeroed
    assert any("zero_mu_t_derivs is not set" in m for m in messages) is not zeroed
