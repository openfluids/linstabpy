# SPDX-License-Identifier: GPL-3.0-only
"""Shared MPI subprocess helpers for test harnesses."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys


def run_mpi_python(
    n_ranks: int, script: str, timeout: float | None = None
) -> subprocess.CompletedProcess[str]:
    """Launch a Python script under mpiexec and return the completed process.

    ``timeout`` kills the mpiexec process group when the ranks stop answering.
    """
    # Pass env explicitly: when petsc4py is already imported in the parent,
    # inheriting os.environ implicitly via subprocess causes mpiexec to exit
    # with code 1 and no output. An explicit dict copy avoids this.
    command = ["mpiexec", "-n", str(n_ranks), sys.executable, "-c", script]
    if timeout is None:
        return subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            env=dict(os.environ),
        )
    proc = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=dict(os.environ),
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = proc.communicate()
        raise subprocess.TimeoutExpired(command, timeout, output=out, stderr=err) from None
    return subprocess.CompletedProcess(command, proc.returncode, out, err)


def parse_mpi_reports(stdout: str) -> list[dict]:
    """Extract the JSON reports printed by MPI rank scripts.

    ``mpiexec`` merges the output of the ranks and can put two reports on one
    line, or a report after other text. Read each JSON object where it starts.
    """
    decoder = json.JSONDecoder()
    reports = []
    start = stdout.find("{")
    while start != -1:
        report, end = decoder.raw_decode(stdout, start)
        reports.append(report)
        start = stdout.find("{", end)
    return reports


def assert_split_ownership(reports: list[dict], n_ranks: int) -> None:
    """Verify that MPI ownership ranges partition the matrix correctly."""
    assert len(reports) == n_ranks, reports
    reports = sorted(reports, key=lambda item: item["rank"])
    assert {report["rank"] for report in reports} == set(range(n_ranks))

    ranges = [tuple(report["ownership_range"]) for report in reports]
    assert len(set(ranges)) == n_ranks
    assert ranges[0][0] == 0
    for prev, curr in zip(ranges, ranges[1:]):
        assert prev[1] == curr[0], ranges

    nrows = reports[0]["nrows"]
    assert ranges[-1][1] == nrows
    assert sum(r1 - r0 for r0, r1 in ranges) == nrows
    assert any(r0 > 0 for r0, _ in ranges)
