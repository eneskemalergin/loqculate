"""loqculate.compat: ports of the original Pino 2020 scripts.

These classes reproduce the numerical rules of:
  - ``old/calculate-loq.py``: :class:`OriginalWLS`
  - ``old/loq_by_cv.py``: :class:`OriginalCV`

:class:`OriginalWLS` fits with SciPy's TRF solver where the script uses lmfit,
so on some peptides the two reach different optima and report different LODs.

They satisfy the :class:`~loqculate.models.base.CalibrationModel` interface so
they can be used anywhere :class:`~loqculate.models.PiecewiseCF`, :class:`~loqculate.models.PiecewiseWLS`, or :class:`~loqculate.models.EmpiricalCV` are used, including the
CLI (``loqculate fit --model original_wls``).

The intent is reproducibility: users who published results with the legacy
scripts can verify agreement with loqculate's engine, and new users can
compare both approaches side-by-side.
"""

from loqculate.compat.cv import OriginalCV
from loqculate.compat.wls import OriginalWLS

__all__ = ["OriginalWLS", "OriginalCV"]
