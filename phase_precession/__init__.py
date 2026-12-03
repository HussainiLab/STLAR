"""Theta phase precession analysis (experimental).

Standalone numpy/scipy implementation; see README.md for status and caveats.
NOT yet validated on real recordings.
"""

from .phase_precession_linear import (  # noqa: F401
    theta_phase,
    phase_at,
    linear_axis,
    Run,
    find_runs,
    direction_rate_map,
    find_field,
    circ_lin_regression,
    mardia_circ_lin_corr,
    shuffle_pvalue,
    PrecessionResult,
    analyse_unit,
    plot_precession,
)

__all__ = [
    "theta_phase",
    "phase_at",
    "linear_axis",
    "Run",
    "find_runs",
    "direction_rate_map",
    "find_field",
    "circ_lin_regression",
    "mardia_circ_lin_corr",
    "shuffle_pvalue",
    "PrecessionResult",
    "analyse_unit",
    "plot_precession",
]
