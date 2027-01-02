"""Regenerates the type stubs of the compiled module and trims their trailing blanks.

Run it with the interpreter that has the built package and pybind11-stubgen installed:

    python tools/regenerate_stubs.py

The stubs under ``src/ctrexselector/_core`` are written by this script alone and are never edited by hand.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pybind11_stubgen

COMPILED_MODULE = "ctrexselector._core"
# pybind11 prints an enum default without its module, so the generator is told where the enum lives
ENUM_LOCATIONS = ["SVDMethod:ctrexselector._core.ml_methods", "NormType:ctrexselector._core.ml_methods"]


def generate(source_dir: Path) -> None:
    """Runs pybind11-stubgen on the compiled module and writes the stubs below ``source_dir``."""
    arguments = [COMPILED_MODULE, "-o", str(source_dir)]
    for location in ENUM_LOCATIONS:
        arguments += ["--enum-class-locations", location]
    pybind11_stubgen.main(arguments)


def trim(stub_dir: Path) -> int:
    """Removes the trailing blanks of every stub below ``stub_dir`` and returns the number of changed lines."""
    changed = 0
    for stub in sorted(stub_dir.rglob("*.pyi")):
        lines = stub.read_text(encoding="utf-8").split("\n")
        trimmed = [line.rstrip() for line in lines]
        changed += sum(old != new for old, new in zip(lines, trimmed))
        stub.write_text("\n".join(trimmed), encoding="utf-8")
    return changed


def main() -> None:
    """Generates the stubs and trims them."""
    default_source_dir = Path(__file__).resolve().parent.parent / "src"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-dir", type=Path, default=default_source_dir,
                        help="folder that holds the package ctrexselector (default: src beside tools)")
    source_dir = parser.parse_args().source_dir
    generate(source_dir)
    changed = trim(source_dir / "ctrexselector" / "_core")
    print(f"Trimmed trailing blanks in {changed} lines.")


if __name__ == "__main__":
    main()
