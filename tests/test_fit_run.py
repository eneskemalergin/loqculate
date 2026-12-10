"""Tests for a whole ``loqculate fit`` run: the table it writes and its exit status."""

from __future__ import annotations

import csv
import subprocess
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import loqculate.cli as cli
from loqculate.io import read_calibration_data

DEMO = Path(__file__).resolve().parents[1] / "data" / "demo"
LEVELS = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0)


def _curve(peptide: str, levels=LEVELS) -> list[tuple[str, float, float]]:
    """Return generic-format rows for a plateau-then-line curve, three replicates per level."""
    rng = np.random.default_rng(len(peptide))
    rows = []
    for x in levels:
        for _ in range(3):
            rows.append((peptide, x, max(50.0, 40.0 * x) + float(rng.normal(0.0, 2.0))))
    return rows


def _write_input(tmp_path: Path, rows) -> Path:
    path = tmp_path / "curves.csv"
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["peptide", "concentration", "area"])
        writer.writerows(rows)
    return path


def _argv(data: Path, out: Path, *extra: str) -> list[str]:
    return [
        "loqculate",
        "fit",
        str(data),
        str(data.parent / "unused_map.csv"),
        "--format",
        "generic",
        "--output_path",
        str(out),
        "--plot",
        "n",
        "--bootreps",
        "10",
        "--n_threads",
        "1",
        "--chunk_size",
        "1",
        *extra,
    ]


def _table(out: Path) -> list[list[str]]:
    with open(out / "figuresofmerit.csv", newline="") as fh:
        return list(csv.reader(fh))


@pytest.fixture
def thread_pool(monkeypatch):
    """Run the workers in threads, so a test can replace what they do."""
    monkeypatch.setattr(cli, "ProcessPoolExecutor", ThreadPoolExecutor)


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--chunk_size", "0"),
        ("--chunk_size", "-5"),
        ("--chunk_size", "ten"),
        ("--n_threads", "0"),
        ("--n_threads", "-2"),
    ],
)
def test_bad_chunk_size_or_worker_count_is_refused(flag, value, capsys) -> None:
    """A chunk size below 1, or a worker count that is neither >= 1 nor -1, stops at parsing."""
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(["fit", "data.csv", "map.csv", flag, value])
    assert exc.value.code == 2
    assert flag in capsys.readouterr().err


def test_all_cpus_and_one_peptide_per_chunk_are_accepted() -> None:
    args = cli.build_parser().parse_args(
        ["fit", "data.csv", "map.csv", "--n_threads", "-1", "--chunk_size", "1"]
    )
    assert (args.n_threads, args.chunk_size) == (-1, 1)


def test_rows_follow_input_order_and_ids_with_commas_stay_one_field(
    tmp_path, monkeypatch, thread_pool
) -> None:
    """One row per peptide, in input order, six fields each, even for an ID with a comma or quote."""
    peptides = ["ZETA", "ALPHA,BETA", 'MID"Q']
    data = _write_input(tmp_path, [row for pep in peptides for row in _curve(pep)])
    monkeypatch.setattr(sys, "argv", _argv(data, tmp_path))

    cli.main()

    table = _table(tmp_path)
    assert table[0] == ["peptide", "LOD", "LOQ", "slope", "intercept_linear", "intercept_noise"]
    assert [row[0] for row in table[1:]] == peptides
    assert all(len(row) == 6 for row in table)
    assert all(np.isfinite(float(row[1])) for row in table[1:])


def test_failed_chunk_writes_nan_rows_and_exits_1(tmp_path, monkeypatch, capsys) -> None:
    """Peptides of a chunk whose worker died are written as nan, and the run exits 1."""

    class _SecondChunkDies(ThreadPoolExecutor):
        def __init__(self, max_workers=None):
            super().__init__(max_workers=1)
            self._submitted = 0

        def submit(self, fn, /, *args, **kwargs):
            self._submitted += 1
            if self._submitted == 2:
                future = Future()
                future.set_exception(BrokenProcessPool("worker died"))
                return future
            return super().submit(fn, *args, **kwargs)

    monkeypatch.setattr(cli, "ProcessPoolExecutor", _SecondChunkDies)
    peptides = ["PEPA", "PEPB", "PEPC"]
    data = _write_input(tmp_path, [row for pep in peptides for row in _curve(pep)])
    monkeypatch.setattr(sys, "argv", _argv(data, tmp_path))

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 1
    table = _table(tmp_path)
    assert [row[0] for row in table[1:]] == peptides
    assert table[2][1:3] == ["nan", "nan"]
    assert np.isfinite(float(table[1][1])) and np.isfinite(float(table[3][1]))
    err = capsys.readouterr().err
    assert "worker died" in err
    assert "1 of 3 peptides were not processed" in err


def test_some_failed_fits_still_exit_0(tmp_path, monkeypatch, capsys, thread_pool) -> None:
    """A peptide whose fit raises is counted on stderr; the others make the run a success."""
    rows = _curve("GOOD") + _curve("TWO_LEVELS", levels=(1.0, 2.0)) + _curve("ALSO_GOOD")
    data = _write_input(tmp_path, rows)
    monkeypatch.setattr(sys, "argv", _argv(data, tmp_path))

    cli.main()

    table = _table(tmp_path)
    assert table[2][:3] == ["TWO_LEVELS", "nan", "nan"]
    assert "1 of 3 peptides could not be fitted" in capsys.readouterr().err


def test_no_peptide_with_a_result_exits_1(tmp_path, monkeypatch, capsys, thread_pool) -> None:
    """When every fit raises, the table is still written and the run exits 1."""
    rows = _curve("A", levels=(1.0, 2.0)) + _curve("B", levels=(1.0, 2.0))
    data = _write_input(tmp_path, rows)
    monkeypatch.setattr(sys, "argv", _argv(data, tmp_path))

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 1
    assert len(_table(tmp_path)) == 3
    assert "no peptide has a result" in capsys.readouterr().err


def test_interrupted_run_keeps_the_previous_table(tmp_path, monkeypatch) -> None:
    """A run that stops before its last row leaves the earlier table untouched."""

    class _PoolThatCannotStart:
        def __init__(self, max_workers=None):
            raise OSError("cannot start workers")

    monkeypatch.setattr(cli, "ProcessPoolExecutor", _PoolThatCannotStart)
    previous = "peptide,LOD,LOQ,slope,intercept_linear,intercept_noise\nOLD,1.0,2.0,3.0,4.0,5.0\n"
    (tmp_path / "figuresofmerit.csv").write_text(previous)
    data = _write_input(tmp_path, _curve("NEW"))
    monkeypatch.setattr(sys, "argv", _argv(data, tmp_path))

    with pytest.raises(OSError, match="cannot start workers"):
        cli.main()

    assert (tmp_path / "figuresofmerit.csv").read_text() == previous
    assert sorted(p.name for p in tmp_path.iterdir()) == ["curves.csv", "figuresofmerit.csv"]


def test_each_plot_gets_its_peptides_own_observations(tmp_path, monkeypatch, thread_pool) -> None:
    """The plot step receives exactly the rows of the peptide it plots."""
    rows = _curve("PEPB") + _curve("PEPA", levels=(0.0, 1.0, 3.0, 9.0))
    data = _write_input(tmp_path, rows)
    seen = {}
    monkeypatch.setattr(
        cli, "_plot_one", lambda row, x, y, args: seen.setdefault(row["peptide"], (x, y))
    )
    argv = _argv(data, tmp_path)
    argv[argv.index("--plot") + 1] = "y"
    monkeypatch.setattr(sys, "argv", argv)

    cli.main()

    read = read_calibration_data(str(data), "unused_map.csv", fmt="generic")
    for pep in ("PEPA", "PEPB"):
        mine = read.peptide == pep
        np.testing.assert_array_equal(seen[pep][0], read.concentration[mine])
        np.testing.assert_array_equal(seen[pep][1], read.area[mine])


def test_demo_run_through_main_with_two_worker_processes(tmp_path) -> None:
    """``loqculate fit`` on the demo data, with a real pool of two workers, writes every peptide.

    It runs in a child process, so the workers fork from a process with no other threads.
    """
    data, conc_map = DEMO / "one_protein.csv", DEMO / "filename2samplegroup_map.csv"
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "loqculate.cli",
            "fit",
            str(data),
            str(conc_map),
            "--output_path",
            str(tmp_path),
            "--plot",
            "n",
            "--bootreps",
            "10",
            "--n_threads",
            "2",
            "--chunk_size",
            "5",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert run.returncode == 0, run.stderr
    expected = pd.unique(read_calibration_data(str(data), str(conc_map)).peptide).tolist()
    table = pd.read_csv(tmp_path / "figuresofmerit.csv")
    assert table["peptide"].tolist() == expected
    assert len(expected) == 27
    assert table["LOD"].notna().all() and table["LOQ"].notna().all()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["figuresofmerit.csv"]
