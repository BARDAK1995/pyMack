# Amendment: wave-normal momentum algebraic viscous sign

Amendment recorded: 2026-07-21

## Correction

The sign of the $\alpha^2+\beta^2$ algebraic viscous term in the wave-normal
momentum row was corrected on 2026-07-21.  The corrected positive residual
sign follows from the Newtonian stress tensor in Eq. 8.2b, the spanwise
momentum balance in Eq. 8.5c, and the exact wave rotation:
$\mu(D^2-k^2)s$ in the viscous force becomes $+k^2 V\mu s$ after moving
$-V F_s$ to the residual.

## Historical origin (verified 2026-07-21, superseding the first wording)

Mack's ORIGINAL 1984 AGARD Report 709 prints Eq. 8.9c CORRECTLY
($-(\alpha^2+\beta^2)$; verified against the original typewritten scan,
report page 3-32).  The wrong sign was introduced by the unofficial
2013/2018 LaTeX reproduction of the report (conversion credited in its own
preface to A. Craig and J. Hofferth, June 2013, last updated 2018-02-12;
the preface invites error reports and cites the DTIC handle of the
original).  That reproduction changes the $-k^2$ term of Eq. 8.9c to
$+k^2$ and separately changes the mean-shear coupling
$(\alpha DW-\beta DU)\hat v$ to $(\alpha DW+\beta DU)\hat v$ — printing the
same factor inconsistently later in the equation.  The implemented negative
sign matched the reproduction, which is the copy of the report on disk
(`refPapers/`); pyMack did NOT inherit the reproduction's second error
(its $v$-coupling, $-(\beta/k)U_y$, is correct).  No published correction
of the reproduction was found in a 2026-07-21 literature and code search
(not found is not proven nonexistent); Mack's original requires no
erratum.

## Measured validation impact

`scripts/verification/sign_fix_drift_probe.py` reconstructs the pre-fix pencil
from the corrected pencil by subtracting exactly $2k^2V\mu$ from this one
block.  At the judged conditions probed, both certified two-dimensional
anchors were unaffected to roundoff: $|\Delta c|\leq2.09\times10^{-15}$ and
$|\Delta\omega|\leq2.59\times10^{-16}$.  The oblique Malik Case 3 first-mode
anchor moved by $|\Delta c|=2.64\times10^{-8}$, with
$|\Delta\omega_r|=1.17\times10^{-9}$ and
$|\Delta\omega_i|=1.07\times10^{-9}$; every drift sits orders of magnitude
inside the probe's conservative stability bounds, which are themselves wider
than each case's recorded agreement margin, so all judged verdicts remain
stable.

For the resolved Squire-family spectrum at the Mack Fig. 10.6 M=4.5,
$R=1500$ anchor, minimum-total-distance one-to-one branch matching gives a
$2.97\times10^{-4}$ shift in the least-damped phase-speed eigenvalue and a
$2.98\times10^{-4}$ median shift over 54 candidates.  More strongly damped
resolved branches moved by as much as $5.33\times10^{-3}$.  These measurements
supersede the pre-run order-of-magnitude estimate; none of these Squire-family
quantities was a judged comparison quantity in the certified two-dimensional
corpus.
