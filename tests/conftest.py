"""Shared pytest fixtures for the loqculate test suite."""

import pytest

from loqculate.testing.scenarios import get_scenario


@pytest.fixture(scope="session")
def ideal_single_peptide():
    """Single-peptide arrays from the ideal scenario (first peptide)."""
    ds = get_scenario("ideal_curve").generate()
    mask = ds.peptide == ds.peptide[0]
    return ds.concentration[mask], ds.area[mask]
