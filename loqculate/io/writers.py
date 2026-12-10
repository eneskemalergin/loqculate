"""CSV output for the figures-of-merit table."""

from __future__ import annotations

import csv
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, Union


@contextmanager
def stream_csv_writer(
    output_file: Union[str, Path], columns: list[str]
) -> Iterator[Callable[[dict], None]]:
    """Write rows to a CSV file that appears only when every row is written.

    Rows go to ``<output_file>.tmp`` in the same directory.  When the ``with``
    block ends normally, that file is synced to disk and renamed over
    ``output_file``.  When the block raises, it is removed and an existing
    ``output_file`` stays as it was.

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
    partial = target.with_name(target.name + ".tmp")
    try:
        with open(partial, "w", newline="", encoding="utf-8") as fh:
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
