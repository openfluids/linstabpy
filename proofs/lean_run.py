# SPDX-License-Identifier: GPL-3.0-only
"""Run Lean on generated files and check the axioms of every theorem."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STANDARD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def prove(lean: str, folder: Path, name: str, text: str) -> bool:
    """Write ``name.lean``, run Lean on it and print one line. Other files can import it.

    True only when Lean accepts the file and no theorem uses an axiom outside
    the three standard ones. ``sorry`` is such an axiom.
    """
    spaces, theorems = [], []
    for word, found in re.findall(r"^(namespace|end|theorem) (\S+)", text, re.M):
        if word == "namespace":
            spaces.append(found)
        elif word == "end":
            if spaces and spaces[-1] == found:
                spaces.pop()
        else:
            theorems.append(".".join([*spaces, found]))
    asks = "\n".join(f"#print axioms {theorem}" for theorem in theorems)
    path = folder / f"{name}.lean"
    path.write_text(f"{text}\n{asks}\n", encoding="utf-8")
    start = time.perf_counter()
    run = subprocess.run(
        [lean, "-o", f"{name}.olean", path.name],
        cwd=folder,
        capture_output=True,
        text=True,
        env={**os.environ, "LEAN_PATH": str(folder)},
    )
    seconds = time.perf_counter() - start
    lists = re.findall(r"depends on axioms: \[(.*?)\]", run.stdout, re.S)
    axioms = {axiom.strip() for found in lists for axiom in found.split(",")}
    answers = len(lists) + run.stdout.count("does not depend on any axioms")
    ok = run.returncode == 0 and axioms <= STANDARD_AXIOMS and answers == len(theorems) > 0
    lines = [f"{name}: {len(theorems)} theorems {'proved' if ok else 'FAILED'} in {seconds:.1f} s"]
    if not ok:
        errors = [line for line in run.stdout.splitlines() if "error" in line]
        lines += [f"    {line[:200]}" for line in errors[:3] or [run.stderr[:300]]]
    print("\n".join(lines), flush=True)
    return ok


def main(doc: str, stages: Callable[[argparse.Namespace], list[dict[str, str]]], add=None) -> int:
    """Prove the files of each stage in parallel. A stage can import the stages before it."""
    parser = argparse.ArgumentParser(description=doc.splitlines()[0])
    parser.add_argument("--lean", default=shutil.which("lean"), help="path of the lean program")
    parser.add_argument("--keep", type=Path, help="write the .lean files to this directory")
    parser.add_argument("--jobs", type=int, default=2, help="Lean processes at a time (default 2)")
    parser.add_argument("--plant", action="store_true", help="plant an error; Lean must refuse it")
    if add is not None:
        add(parser)
    args = parser.parse_args()
    if args.lean is None:
        parser.error("lean is not on PATH; install Lean 4 or pass --lean")
    # Lean runs in another folder. Keep a link as it is: elan reads the name of the program.
    args.lean = os.path.abspath(shutil.which(args.lean) or args.lean)
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch).resolve()  # never shared: later stages import what is in it
        for files in stages(args):
            with ThreadPoolExecutor(args.jobs) as pool:
                done = list(pool.map(lambda f: prove(args.lean, folder, *f), files.items()))
            if args.keep is not None:
                args.keep.mkdir(parents=True, exist_ok=True)
                for name in files:
                    shutil.copy(folder / f"{name}.lean", args.keep)
            if not all(done):
                return 1
    return 0
