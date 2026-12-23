# SPDX-License-Identifier: GPL-3.0-only
"""The report parser that every MPI test depends on."""

from __future__ import annotations

import json

import pytest

from tests.mpi_helpers import parse_mpi_reports


@pytest.mark.parametrize("separator", ["\n", "", " ", "\n\nWARNING: unused option\n"])
def test_every_report_is_read_however_mpiexec_joins_them(separator: str) -> None:
    reports = [{"rank": rank, "nested": {"rows": [rank, 7]}} for rank in range(4)]
    stdout = separator.join(json.dumps(report) for report in reports)
    assert parse_mpi_reports(f"startup text {stdout}\n") == reports


def test_output_without_reports_gives_an_empty_list() -> None:
    assert parse_mpi_reports("no report here\n") == []


def test_a_truncated_report_is_an_error() -> None:
    with pytest.raises(json.JSONDecodeError):
        parse_mpi_reports('{"rank": 0}\n{"rank": 1')
