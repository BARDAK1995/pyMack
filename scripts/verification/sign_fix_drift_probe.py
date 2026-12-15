"""Measure eigenvalue drift from the wave-normal momentum sign correction.

The corrected assembler is evaluated once per case.  The pre-fix pencil is
reconstructed algebraically by subtracting twice the corrected ``k^2 V mu``
term from the wave-normal self-block; no alternate solver path is maintained.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("PYMACK_NO_BANNER", "1")

import numpy as np
from scipy import linalg
from scipy.optimize import linear_sum_assignment

import pymack
from pymack import CompressibleBlasiusProfile
from pymack.solver import (
    apply_dirichlet_freestream_bc_3d,
    apply_wall_bc_3d,
    assemble_temporal_compressible_3d_evp,
)


@dataclass(frozen=True)
class ProbeCase:
    case_id: str
    mode: str
    profile: object
    alpha: float
    beta: float
    reynolds: float
    mach: float
    prandtl: float
    gamma: float
    n_collocation: int
    y_max: float
    wall_bc: str
    length_scale: str
    lambda_mu_ratio: float
    target_omega: complex
    tolerance_kind: str
    tolerance_real: float | None
    tolerance_imag_relative: float
    verdict_path: str


def _malik_profile(mach: float, t0_rankine: float, eta_max: float, n_points: int):
    gamma = 1.4
    prandtl = 0.7
    t0_kelvin = t0_rankine * 5.0 / 9.0
    t_edge = t0_kelvin / (1.0 + 0.5 * (gamma - 1.0) * mach**2)
    t_recovery = t_edge * (
        1.0 + 0.5 * (gamma - 1.0) * prandtl**0.5 * mach**2
    )
    return CompressibleBlasiusProfile(
        Ma=mach,
        T_edge=t_edge,
        T_wall=t_recovery,
        gamma=gamma,
        Pr=prandtl,
        wall_bc="adiabatic",
        viscosity_model="sutherland",
        sutherland_S=198.6 / 1.8,
        n_points=n_points,
        eta_max=eta_max,
    )


def _cases():
    return [
        ProbeCase(
            case_id="mack_fig10_6_M45_R1500",
            mode="second mode, 2-D anchor",
            profile=pymack.make_mack_profile(4.5, condition="table_11_1"),
            alpha=0.2225,
            beta=0.0,
            reynolds=1500.0,
            mach=4.5,
            prandtl=0.72,
            gamma=1.4,
            n_collocation=120,
            y_max=40.0,
            wall_bc="isothermal",
            length_scale="L_star",
            lambda_mu_ratio=0.0,
            target_omega=0.2225 * (0.9107339069493915 + 0.01519070772001141j),
            tolerance_kind="relative change in omega_i",
            tolerance_real=None,
            tolerance_imag_relative=0.15,
            verdict_path="verification/second_mode/mack_fig10_6_M45/verdict.json",
        ),
        ProbeCase(
            case_id="malik_case5",
            mode="second mode, 2-D anchor",
            profile=_malik_profile(10.0, 4200.0, 70.0, 6000),
            alpha=0.12,
            beta=0.0,
            reynolds=1000.0,
            mach=10.0,
            prandtl=0.7,
            gamma=1.4,
            n_collocation=280,
            y_max=140.0,
            wall_bc="isothermal",
            length_scale="L_star",
            lambda_mu_ratio=1.2,
            target_omega=0.1158647 + 0.0001529j,
            tolerance_kind="abs(omega_r), relative omega_i",
            tolerance_real=1.0e-4,
            tolerance_imag_relative=0.08,
            verdict_path="verification/second_mode/malik_case5/verdict.json",
        ),
        ProbeCase(
            case_id="malik_case3",
            mode="first mode, oblique",
            profile=_malik_profile(2.5, 600.0, 25.0, 3000),
            alpha=0.06,
            beta=0.10,
            reynolds=3000.0,
            mach=2.5,
            prandtl=0.7,
            gamma=1.4,
            n_collocation=200,
            y_max=55.0,
            wall_bc="isothermal",
            length_scale="L_star",
            lambda_mu_ratio=1.2,
            target_omega=0.0367340 + 0.0005840j,
            tolerance_kind="abs(omega_r), relative omega_i",
            tolerance_real=1.0e-4,
            tolerance_imag_relative=0.06,
            verdict_path="verification/first_mode/malik_case3/verdict.json",
        ),
    ]


def _assemble_pair(case: ProbeCase):
    A_new, B, _y, D1, n, alpha, beta, bf = (
        assemble_temporal_compressible_3d_evp(
            case.profile,
            case.alpha,
            case.beta,
            case.reynolds,
            case.mach,
            case.prandtl,
            case.gamma,
            N=case.n_collocation,
            y_max=case.y_max,
            length_scale=case.length_scale,
            lambda_mu_ratio=case.lambda_mu_ratio,
        )
    )
    A_old = A_new.copy()
    k2 = alpha**2 + beta**2
    s_rows = slice(3 * n, 4 * n)
    s_cols = slice(2 * n, 3 * n)
    algebraic_term = k2 * np.diag(bf["mu"] / (case.reynolds * bf["rho"]))
    A_old[s_rows, s_cols] -= 2.0 * algebraic_term

    pencils = []
    for A in (A_old, A_new):
        A_bc = A.copy()
        B_bc = B.copy()
        apply_wall_bc_3d(A_bc, B_bc, D1, n, wall_bc=case.wall_bc)
        apply_dirichlet_freestream_bc_3d(A_bc, B_bc, n)
        pencils.append((A_bc, B_bc))
    return pencils, (A_old, A_new, B, n)


def _physical_eigenvalues(A, B):
    values = linalg.eigvals(
        A,
        B,
        overwrite_a=True,
        check_finite=False,
    )
    keep = (
        np.isfinite(values)
        & (values.real > -0.5)
        & (values.real < 1.5)
        & (np.abs(values.imag) < 0.5)
    )
    return values[keep]


def _nearest(values, target):
    if values.size == 0:
        raise RuntimeError(f"no physical eigenvalue candidates near {target!r}")
    return complex(values[np.argmin(np.abs(values - target))])


def _case_result(case: ProbeCase):
    pencils, raw = _assemble_pair(case)
    old_values = _physical_eigenvalues(*pencils[0])
    new_values = _physical_eigenvalues(*pencils[1])
    target_c = case.target_omega / case.alpha
    new_c = _nearest(new_values, target_c)
    old_c = _nearest(old_values, new_c)
    old_omega = case.alpha * old_c
    new_omega = case.alpha * new_c

    delta_r = abs(new_omega.real - old_omega.real)
    delta_i = abs(new_omega.imag - old_omega.imag)
    delta_i_relative = delta_i / abs(case.target_omega.imag)
    stable = delta_i_relative <= case.tolerance_imag_relative
    if case.tolerance_real is not None:
        stable = stable and delta_r <= case.tolerance_real

    return {
        "case": case.case_id,
        "mode": case.mode,
        "alpha": case.alpha,
        "beta": case.beta,
        "old_c": [old_c.real, old_c.imag],
        "new_c": [new_c.real, new_c.imag],
        "old_omega": [old_omega.real, old_omega.imag],
        "new_omega": [new_omega.real, new_omega.imag],
        "delta_abs_c": abs(new_c - old_c),
        "delta_omega_r_abs": delta_r,
        "delta_omega_i_abs": delta_i,
        "delta_omega_i_relative_to_reference": delta_i_relative,
        "tolerance": {
            "kind": case.tolerance_kind,
            "omega_r_abs": case.tolerance_real,
            "omega_i_relative": case.tolerance_imag_relative,
        },
        "verdict_stable": bool(stable),
        "verdict_path": case.verdict_path,
    }, raw


def _squire_family_diagnostic(case: ProbeCase, raw):
    A_old, A_new, B, n = raw
    s_rows = slice(3 * n, 4 * n)
    s_cols = slice(2 * n, 3 * n)
    pencils = []
    for A in (A_old, A_new):
        A_s = A[s_rows, s_cols].copy()
        B_s = B[s_rows, s_cols].copy()
        for boundary in (0, n - 1):
            A_s[boundary, :] = 0.0
            B_s[boundary, :] = 0.0
            A_s[boundary, boundary] = 1.0
        pencils.append((A_s, B_s))

    old_values = _physical_eigenvalues(*pencils[0])
    new_values = _physical_eigenvalues(*pencils[1])
    if old_values.size == 0 or new_values.size == 0:
        raise RuntimeError("no finite Squire-family candidates found")
    old_indices, new_indices = linear_sum_assignment(
        np.abs(old_values[:, None] - new_values[None, :])
    )
    matched_old = old_values[old_indices]
    matched_new = new_values[new_indices]
    deltas = np.abs(matched_new - matched_old)
    representative = int(np.argmax(matched_new.imag))
    old_c = matched_old[representative]
    new_c = matched_new[representative]
    return {
        "case": case.case_id,
        "quantity": "resolved Squire-family phase speed c",
        "candidate_count": int(deltas.size),
        "matching": "minimum-total-distance one-to-one assignment",
        "representative_old_c": [float(old_c.real), float(old_c.imag)],
        "representative_new_c": [float(new_c.real), float(new_c.imag)],
        "representative_delta_abs_c": float(deltas[representative]),
        "median_delta_abs_c": float(np.median(deltas)),
        "max_delta_abs_c": float(np.max(deltas)),
    }


def main():
    results = []
    squire = None
    for case in _cases():
        result, raw = _case_result(case)
        results.append(result)
        if case.case_id == "mack_fig10_6_M45_R1500":
            squire = _squire_family_diagnostic(case, raw)

    report = {
        "method": (
            "old pencil = corrected pencil - 2*k^2*diag(mu/(Re*rho)) "
            "in the wave-normal self-block"
        ),
        "cases": results,
        "squire_family_diagnostic": squire,
        "all_verdicts_stable": all(row["verdict_stable"] for row in results),
    }
    print(json.dumps(report, indent=2))
    return 0 if report["all_verdicts_stable"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
