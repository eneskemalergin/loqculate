"""Check that every version string agrees and that CHANGELOG.md is ready for that version.

Usage, from the repository root::

    python3 .github/scripts/check_release_metadata.py            # every push
    python3 .github/scripts/check_release_metadata.py --tag v1.2.3  # a release tag

The version in pyproject.toml must appear, and only that version, in each place
listed in VERSION_SITES.  CHANGELOG.md must open with either an
``[Unreleased]`` section or the section for that version, and the section for
that version must pass changelog_section.sh (present once, dated, not empty).
With ``--tag``, the tag must also be ``v`` followed by that version.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

# Each file that states the package version, and the pattern that finds it.
VERSION_SITES = [
    ("pyproject.toml", r'^version = "([^"]+)"$'),
    ("loqculate/__init__.py", r'^__version__ = "([^"]+)"$'),
    ("CITATION.cff", r'^version: "?([^"\s]+)"?$'),
    ("README.md", r"badge/version-([0-9][0-9.]*)-"),
    ("README.md", r"^\s*version\s*=\s*\{([^}]+)\},?$"),
    ("wiki/Home.md", r"documents loqculate v([0-9][0-9.]*[0-9])"),
    ("wiki/_Footer.md", r"^loqculate v([0-9][0-9.]*[0-9])"),
    ("wiki/CLI-Reference.md", r"^loqculate v([0-9][0-9.]*[0-9])\."),
    ("wiki/Installation.md", r"^loqculate v([0-9][0-9.]*[0-9]) supports"),
]


def find_versions(root: Path) -> tuple[list[tuple[str, str]], list[str]]:
    """Return the (file, version) pairs found, and an error for each site found other than once."""
    found, errors = [], []
    for name, pattern in VERSION_SITES:
        text = (root / name).read_text(encoding="utf-8")
        matches = re.findall(pattern, text, flags=re.MULTILINE)
        if len(matches) != 1:
            errors.append(
                f"{name}: expected one version matching {pattern!r}, found {len(matches)}"
            )
            continue
        found.append((name, matches[0]))
    return found, errors


def check_changelog(root: Path, version: str) -> list[str]:
    """Return errors for the CHANGELOG: its first section, and the section for ``version``."""
    errors = []
    headers = re.findall(r"^## (.+)$", (root / "CHANGELOG.md").read_text(encoding="utf-8"), re.M)
    if not headers:
        return ["CHANGELOG.md: no '## ' section"]
    first = headers[0]
    if not (first.startswith("[Unreleased]") or first.startswith(f"[{version}]")):
        errors.append(
            f"CHANGELOG.md: the first section is {first!r}, not [Unreleased] or [{version}]"
        )
    script = root / ".github" / "scripts" / "changelog_section.sh"
    run = subprocess.run(
        ["bash", str(script), str(root / "CHANGELOG.md"), version],
        capture_output=True,
        text=True,
    )
    if run.returncode != 0:
        errors.append(f"CHANGELOG.md: {run.stderr.strip()}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", help="release tag, such as v1.2.3, that must match the version")
    parser.add_argument("--root", default=".", help="repository root (default: current directory)")
    args = parser.parse_args()
    root = Path(args.root)

    found, errors = find_versions(root)
    if found:
        version = found[0][1]
        errors += [f"{name}: version {v}, not {version}" for name, v in found if v != version]
        if args.tag is not None and args.tag != f"v{version}":
            errors.append(f"tag {args.tag} does not match version {version}")
        errors += check_changelog(root, version)

    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    if not errors:
        print(f"release metadata agrees on version {found[0][1]}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
