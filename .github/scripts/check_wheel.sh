#!/usr/bin/env bash
# Install the built wheel into a clean environment and run the installed command.
# Usage, from the repository root after `uv build --out-dir DIST`:
#   bash .github/scripts/check_wheel.sh DIST WORK
# WORK is an empty scratch directory for the environment and the demo output.
set -euo pipefail

dist=${1:?missing dist directory}
work=${2:?missing work directory}
repo=$(pwd)

version=$(sed -n 's/^version = "\([^"]*\)"/\1/p' pyproject.toml | head -n1)
wheel="$dist/loqculate-$version-py3-none-any.whl"
[[ -f "$wheel" ]] || {
  echo "no wheel for version $version in $dist: $(ls "$dist")" >&2
  exit 1
}
[[ -f "$dist/loqculate-$version.tar.gz" ]] || {
  echo "no sdist for version $version in $dist" >&2
  exit 1
}

uv venv -q "$work/venv"
uv pip install -q --python "$work/venv" "$wheel"
if [[ -x "$work/venv/bin/python" ]]; then
  bin="$work/venv/bin"
else
  bin="$work/venv/Scripts"
fi

# Run from the scratch directory, so the checkout is not importable.
cd "$work"

installed=$("$bin/python" -I -c "import loqculate; print(loqculate.__version__)")
[[ "$installed" == "$version" ]] || {
  echo "installed __version__ $installed does not match pyproject.toml $version" >&2
  exit 1
}
cli=$("$bin/loqculate" --version)
[[ "$cli" == "loqculate $version" ]] || {
  echo "loqculate --version printed '$cli', expected 'loqculate $version'" >&2
  exit 1
}

declared=$(grep -c 'py\.typed' "$repo/pyproject.toml" || true)
packed=$("$bin/python" -I -c "import sys, zipfile; print(sum(n.endswith('/py.typed') for n in zipfile.ZipFile(sys.argv[1]).namelist()))" "$wheel")
if [[ "$declared" -gt 0 && "$packed" -eq 0 ]] || [[ "$declared" -eq 0 && "$packed" -gt 0 ]]; then
  echo "py.typed declared $declared time(s) in pyproject.toml, $packed in the wheel" >&2
  exit 1
fi

"$bin/loqculate" fit "$repo/data/demo/one_protein.csv" "$repo/data/demo/filename2samplegroup_map.csv" \
  --output_path demo --plot n --n_threads 2 --bootreps 10
rows=$(($(wc -l < demo/figuresofmerit.csv) - 1))
[[ "$rows" -eq 27 ]] || {
  echo "the installed command wrote $rows rows for the 27 demo peptides" >&2
  exit 1
}
echo "wheel $version installs, reports its version, and fits the demo data"
