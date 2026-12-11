# Development

A passing test can still encode the wrong LOD or LOQ. Coverage does not prove a figure of merit is defensible.

Install as on [Installation](Installation). Then:

```bash
uv run pytest
uv run ruff check loqculate/ tests/
uv run ruff format --check loqculate/ tests/
```

CI runs ruff on Linux, and pytest on Linux, macOS, and Windows, on x64 and arm64. It also builds the wheel and the sdist and runs the installed `loqculate` on `data/demo/`, checks that every version string agrees and that `CHANGELOG.md` has a section for that version (`python3 .github/scripts/check_release_metadata.py`), and runs the tests on the lowest dependency versions `pyproject.toml` allows.

## Layout

```text
CLI input -> io readers -> model fit -> LOD / LOQ -> CSV / plots
```

- `loqculate/cli.py`: user interaction. It calls readers and models.
- `loqculate/config.py`: defaults.
- `loqculate/io/`: readers, writers, multipliers, `CalibrationData`.
- `loqculate/models/`: fit / predict / lod / loq.
- `loqculate/utils/`: shared math.
- `loqculate/compat/`: paper-reproduction ports of `old/`.
- `loqculate/plotting/`: figures.
- `loqculate/testing/`: synthetic generators for tests and benches.

## Documentation

Wiki pages are Markdown files in `wiki/` in this repository.

## Pull requests

Open pull requests against `dev`. `main` is the last release.
