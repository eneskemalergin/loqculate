"""CSV output for the figures-of-merit table."""

from __future__ import annotations

import csv
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, Union


@contextmanager
def stream_csv_writer(
    output_file: Union[str, Path], columns: list[str]
) -> Iterator[Callable[[dict], None]]:
    """Write rows to a CSV file that appears only when every row is written.

    Rows go to a new temporary file in the same directory, created by
    :func:`tempfile.mkstemp` (``.<name>.<random>.tmp``), so an existing path or
    a symlink is never opened.  When the ``with`` block ends normally, that
    file gets the mode a new file gets under the current umask, is synced to
    disk, and is renamed over ``output_file``.  When the block raises, it is
    removed and an existing ``output_file`` stays as it was.

    Each value is written as ``str(value)``, and a column missing from a row
    is written empty.  Fields are quoted when needed, so an ID with a comma or
    a quote stays one field.

    Usage
    -----
    >>> with stream_csv_writer('fom.csv', ['peptide', 'LOD', 'LOQ']) as write:
    ...     for row in results:
    ...         write(row)
    """
    target = Path(output_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    partial = Path(name)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as fh:
            # mkstemp creates the file readable by its owner only; give the
            # table the permissions an ordinary new file would get.
            os.chmod(partial, _new_file_mode())
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(columns)

            def write(row: dict) -> None:
                writer.writerow([str(row.get(c, "")) for c in columns])

            yield write
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(partial, target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def _new_file_mode() -> int:
    """Return the mode a new file gets under the current umask (``0o666`` without the umask bits)."""
    umask = os.umask(0)
    os.umask(umask)
    return 0o666 & ~umask
