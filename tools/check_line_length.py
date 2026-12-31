#!/usr/bin/env python3
"""Report the tracked lines over the project ruler of 120 characters.

Usage: python3 tools/check_line_length.py [PATH ...]

A PATH is relative to the root of the repository, and without one every tracked file is read. Exempt are the
generated type stubs (.pyi), the license texts, the exported test data (.csv), binary files, and the rows of
Markdown tables, which cannot break. The exit status is 1 when a line is reported.
"""
import pathlib
import subprocess
import sys

RULER = 120
ROOT = pathlib.Path(__file__).resolve().parents[1]


def tracked_files(paths):
    """Return the tracked files under the given paths, relative to the root of the repository."""
    command = ["git", "-C", str(ROOT), "ls-files", "-z", "--", *paths]
    listing = subprocess.run(command, capture_output=True, encoding="utf-8", check=True).stdout
    return [name for name in listing.split("\0") if name]


def is_exempt(name):
    """Return whether the ruler leaves a whole file out."""
    return name.endswith((".pyi", ".csv")) or pathlib.PurePosixPath(name).name == "LICENSE"


def long_lines(name):
    """Yield the number and the length of each line of a file that is over the ruler."""
    try:
        text = (ROOT / name).read_text(encoding="utf-8")
    except (UnicodeDecodeError, FileNotFoundError):  # a binary file, or one that is deleted but still tracked
        return
    for number, line in enumerate(text.split("\n"), 1):
        is_table_row = name.endswith(".md") and line.lstrip().startswith("|")
        if len(line) > RULER and not is_table_row:
            yield number, len(line)


def main():
    names = tracked_files(sys.argv[1:])
    if not names:
        sys.exit("check_line_length.py: no tracked file to read")
    hits = [(name, number, length) for name in names if not is_exempt(name) for number, length in long_lines(name)]
    for name, number, length in hits:
        print(f"{name}:{number}: {length} characters, the ruler is {RULER}")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
