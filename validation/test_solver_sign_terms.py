"""Term-level regression checks for signs in the 3-D temporal assembler."""

from __future__ import annotations

import numpy as np

import pymack.solver as solver


def test_wave_normal_momentum_k2_viscous_term_is_positive(monkeypatch):
    """Isolate the algebraic k^2 coefficient in the wave-normal self-block."""
    n = 4
    zero = np.zeros((n, n))
    y = np.linspace(1.0, 0.0, n)

    def zero_derivatives(_D_eta, _y_max, _N, _L):
        return y, zero.copy(), zero.copy()

    monkeypatch.setattr(solver, "physical_derivatives", zero_derivatives)

    def constant_profile(y_query):
        size = np.asarray(y_query).size
        zeros = np.zeros(size)
        ones = np.ones(size)
        return {
            "U": 0.35 * ones,
            "dU": zeros,
            "d2U": zeros,
            "T": 1.1 * ones,
            "dT": zeros,
            "d2T": zeros,
            "rho": 0.9 * ones,
            "mu": 1.2 * ones,
            "dmu": zeros,
            "dmu_dT": zeros,
            "d2mu_dT2": zeros,
            "kappa": 1.2 * ones,
            "dkappa": zeros,
            "dkappa_dT": zeros,
            "d2kappa_dT2": zeros,
        }

    alpha = 0.21
    beta = 0.13
    reynolds = 800.0
    A, _B, _y, _D1, n_assembled, *_ = (
        solver.assemble_temporal_compressible_3d_evp(
            constant_profile,
            alpha,
            beta,
            reynolds,
            Ma=4.0,
            Pr=0.72,
            gamma=1.4,
            N=n - 1,
            y_max=1.0,
        )
    )

    assert n_assembled == n
    s_row = slice(3 * n, 4 * n)
    s_col = slice(2 * n, 3 * n)
    convection = 1j * alpha * np.diag(np.full(n, 0.35))
    isolated_k2_term = A[s_row, s_col] - convection

    # Mack Eq. 8.5c gives mu*(D2-k^2)s; exact wave rotation preserves it,
    # so moving -V*F to the residual makes the algebraic term +k^2*V*mu.
    # WARNING: the widely circulated 2013/2018 LaTeX REPRODUCTION of AGARD-709
    # prints Eq. 8.9c with the wrong sign in this term (+k^2 instead of -k^2);
    # Mack's ORIGINAL 1984 report is correct (verified against the original
    # scan, report p. 3-32). Do not "fix" this sign to match the reproduction.
    expected = (alpha**2 + beta**2) * np.diag(
        np.full(n, 1.2 / (0.9 * reynolds))
    )
    np.testing.assert_allclose(isolated_k2_term, expected, rtol=0.0, atol=1.0e-15)
