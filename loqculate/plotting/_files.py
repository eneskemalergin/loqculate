"""File names for per-peptide figures.

Peptide IDs come from the input file, so a figure's file name is built from
the ID only after every character that is not valid in a file name on Linux,
macOS, or Windows is replaced. Path separators are among those characters, so
a figure is always written inside the output directory.
"""

from __future__ import annotations

import re
from pathlib import Path

_INVALID_IN_FILE_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def figure_path(output_path: str | Path, peptide_name: str, suffix: str = "") -> Path:
    """Return the path a peptide's figure is saved to.

    Parameters
    ----------
    output_path:
        A directory, or a full file path. A path that is not an existing
        directory is returned unchanged.
    peptide_name:
        Peptide ID from the input. Each of ``< > : " / \\ | ? *`` and each
        control character becomes ``_``. Trailing dots and spaces are removed,
        and an ID left empty, ``.``, or ``..`` becomes ``_``.
    suffix:
        Text added after the peptide part of the file name, such as ``"_cv"``.

    Returns
    -------
    Path
        ``output_path / f"{name}{suffix}.png"`` when ``output_path`` is a
        directory, otherwise ``output_path``.

    Notes
    -----
    Two IDs that differ only in replaced characters get the same file name,
    and the later figure overwrites the earlier one.
    """
    out = Path(output_path)
    if not out.is_dir():
        return out
    name = _INVALID_IN_FILE_NAME.sub("_", peptide_name).rstrip(". ")
    if not name:
        name = "_"
    return out / f"{name}{suffix}.png"
