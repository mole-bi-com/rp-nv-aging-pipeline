"""
Radical Pair Module (with Hyperfine)
======================================

Simulates FADH•/Trp• radical pair dynamics with explicit hyperfine coupling,
mapping singlet/triplet yields to free radical concentration [R•].

Physics chain:
  Photoexcitation → FADH• + Trp• → Singlet/Triplet interconversion
    (mediated by Zeeman + Hyperfine coupling)
    → Recombination (product) OR Escape (free radical)

Hyperfine coupling enables S-T mixing even at zero magnetic field
(cf. the "low field effect" — Timmel et al. 1998).

Reference:
  - Timmel et al., Chem. Phys. Lett. 1998 — RP mechanism
  - Hore, PNAS 2007 — cryptochrome magnetoreception
  - Maeda et al., Mol. Phys. 2021 — radical escape rates
  - Lee et al., APL Quantum 2024 — quantum simulation of RP
"""

import numpy as np
import qutip as qt
from scipy.linalg import expm

# ─── Physical constants ────────────────────────────────────────────────
MU_B_MUEV = 5.7883818012e-5 * 1e6   # Bohr magneton [μeV/T]


# ─── Singlet/Triplet projectors (electron subspace: 2×2) ──────────────
def _singlet_dm_ee():
    """Singlet density matrix |S⟩⟨S| in the 2-electron subspace (4×4)."""
    up, dn = qt.basis(2, 0), qt.basis(2, 1)
    S = (qt.tensor(up, dn) - qt.tensor(dn, up)) / np.sqrt(2)
    return S * S.dag()


def _triplet_dm_ee():
    """Triplet density matrix P_T in the 2-electron subspace (4×4)."""
    up, dn = qt.basis(2, 0), qt.basis(2, 1)
    tp = qt.tensor(up, up)
    t0 = (qt.tensor(up, dn) + qt.tensor(dn, up)) / np.sqrt(2)
    tm = qt.tensor(dn, dn)
    return tp * tp.dag() + t0 * t0.dag() + tm * tm.dag()


def _expand_op(op_ee, n_nuc):
    """Expand a 4×4 electron operator to include nuclear spins."""
    if n_nuc == 0:
        return op_ee
    id_nuc = qt.tensor(*([qt.identity(2)] * n_nuc))
    return qt.tensor(op_ee, id_nuc)


def _full_projectors(n_nuc):
    """Return singlet and triplet projectors expanded to full space."""
    P_S = _expand_op(_singlet_dm_ee(), n_nuc)
    P_T = _expand_op(_triplet_dm_ee(), n_nuc)
    return P_S, P_T


# ─── Full Hamiltonian ──────────────────────────────────────────────────
def _rp_hamiltonian(B_mT, g_A=2.004, g_B=2.002, J=0.0,
                    hfc_A=None, hfc_B=None):
    """
    Full radical pair Hamiltonian with hyperfine coupling.

    H = H_Z + H_HF + H_Ex

    Layout: [e1, e2, nuc1_A, nuc2_A, ..., nuc1_B, nuc2_B, ...]

    Parameters
    ----------
    B_mT : float
        Magnetic field [mT].
    g_A, g_B : float
        g-factors (FADH• ~2.004, Trp• ~2.002).
    J : float
        Exchange coupling [μeV].
    hfc_A : list of float
        Isotropic HFC strengths for radical A's nuclei [μeV].
    hfc_B : list of float
        Isotropic HFC strengths for radical B's nuclei [μeV].

    Returns
    -------
    H : Qobj
        Full Hamiltonian.
    n_nuc : int
        Total number of nuclei.
    """
    if hfc_A is None: hfc_A = []
    if hfc_B is None: hfc_B = []
    n_nuc = len(hfc_A) + len(hfc_B)

    sx, sy, sz = 0.5 * qt.sigmax(), 0.5 * qt.sigmay(), 0.5 * qt.sigmaz()

    # Build identity+operator lists for tensor product construction
    nuc_ids = [qt.identity(2) for _ in range(n_nuc)]
    S1 = [sx, sy, sz]  # e1 operators
    S2 = [sx, sy, sz]  # e2 operators
    I_nuc = [(sx, sy, sz) for _ in range(n_nuc)]  # nuclear spin ops per nucleus

    H = 0 * qt.tensor(*([qt.identity(2)] * (2 + n_nuc)))

    # ── Zeeman ──
    B_val = B_mT
    for i, (s, g) in enumerate([(S1, g_A), (S2, g_B)]):
        for alpha in range(3):  # x, y, z (only z component for now)
            if alpha != 2:  # z-only Zeeman at geomagnetic fields
                continue
            ops = []
            if i == 0:
                ops = [g * s[alpha]] + [qt.identity(2)] + nuc_ids
            else:
                ops = [qt.identity(2)] + [g * s[alpha]] + nuc_ids
            H += MU_B_MUEV * B_val * qt.tensor(*ops)

    # ── Exchange ──
    if abs(J) > 1e-12:
        s1x = qt.tensor(S1[0], qt.identity(2), *nuc_ids) if n_nuc > 0 else qt.tensor(S1[0], qt.identity(2))
        s1y = qt.tensor(S1[1], qt.identity(2), *nuc_ids) if n_nuc > 0 else qt.tensor(S1[1], qt.identity(2))
        s1z = qt.tensor(S1[2], qt.identity(2), *nuc_ids) if n_nuc > 0 else qt.tensor(S1[2], qt.identity(2))

        s2x = qt.tensor(qt.identity(2), S2[0], *nuc_ids) if n_nuc > 0 else qt.tensor(qt.identity(2), S2[0])
        s2y = qt.tensor(qt.identity(2), S2[1], *nuc_ids) if n_nuc > 0 else qt.tensor(qt.identity(2), S2[1])
        s2z = qt.tensor(qt.identity(2), S2[2], *nuc_ids) if n_nuc > 0 else qt.tensor(qt.identity(2), S2[2])

        S1S2 = s1x * s2x + s1y * s2y + s1z * s2z
        ident = qt.tensor(qt.identity(2), qt.identity(2), *nuc_ids) if n_nuc > 0 else qt.tensor(qt.identity(2), qt.identity(2))
        H += -J * (2 * S1S2 + 0.5 * ident)

    # ── Hyperfine: S₁·A·I for each nucleus ──
    # Nuclei 0..len(hfc_A)-1 → coupled to e1 (radical A)
    # Nuclei len(hfc_A).. → coupled to e2 (radical B)
    for n_idx, hfc_val in enumerate(hfc_A):
        Ix, Iy, Iz = I_nuc[n_idx]
        for alpha, (S_alpha, I_alpha) in enumerate(zip(S1, [Ix, Iy, Iz])):
            ops = [S_alpha, qt.identity(2)]
            for j in range(n_nuc):
                if j == n_idx:
                    ops.append(I_alpha)
                else:
                    ops.append(qt.identity(2))
            H += hfc_val * qt.tensor(*ops)

    for n_idx, hfc_val in enumerate(hfc_B):
        actual_idx = len(hfc_A) + n_idx
        Ix, Iy, Iz = I_nuc[actual_idx]
        for alpha, (S_alpha, I_alpha) in enumerate(zip(S2, [Ix, Iy, Iz])):
            ops = [qt.identity(2), S_alpha]
            for j in range(n_nuc):
                if j == actual_idx:
                    ops.append(I_alpha)
                else:
                    ops.append(qt.identity(2))
            H += hfc_val * qt.tensor(*ops)

    return H, n_nuc


# ─── RP Dynamics Solver ────────────────────────────────────────────────
def _liouvillian(H, k_S, k_T, P_S, P_T):
    """
    Non-trace-preserving Liouvillian.

    L[ρ] = -i[H, ρ] - (k_S/2){P_S, ρ} - (k_T/2){P_T, ρ}
    """
    L = -1j * (qt.spre(H) - qt.spost(H))
    if k_S > 0:
        L += -k_S / 2 * (qt.spre(P_S) + qt.spost(P_S))
    if k_T > 0:
        L += -k_T / 2 * (qt.spre(P_T) + qt.spost(P_T))
    return L.full()


def compute_radical_yield(B_mT, k_S=0.003, k_T=0.0003, t_max=5000.0,
                          g_A=2.004, g_B=2.002, J=0.0,
                          hfc_A=None, hfc_B=None, n_steps=800):
    """
    Compute singlet yield and escaped radical fraction with hyperfine.

    Φ_S = k_S ∫ Tr[P_S ρ(t)] dt
    Φ_T = k_T ∫ Tr[P_T ρ(t)] dt
    Φ_escape = 1 - Φ_S - Φ_T

    Parameters
    ----------
    B_mT : float
        Magnetic field [mT].
    k_S : float
        Singlet recombination rate [1/ns].
    k_T : float
        Triplet recombination rate [1/ns].
    t_max, n_steps : float, int
        Integration parameters.
    g_A, g_B : float
        g-factors (FADH• ~2.004, Trp• ~2.002).
    J : float
        Exchange coupling [μeV].
    hfc_A : list of float
        Isotropic HFC strengths for radical A [μeV]. Default: [50.0].
    hfc_B : list of float
        Isotropic HFC strengths for radical B [μeV]. Default: [15.0].

    Returns
    -------
    dict with keys: B_mT, phi_S, phi_T, phi_escape, t_arr, P_S_arr, P_T_arr
    """
    if hfc_A is None: hfc_A = [50.0]
    if hfc_B is None: hfc_B = [15.0]

    H, n_nuc = _rp_hamiltonian(B_mT, g_A, g_B, J, hfc_A, hfc_B)
    P_S, P_T = _full_projectors(n_nuc)

    L = _liouvillian(H, k_S, k_T, P_S, P_T)

    # Initial state: |S⟩⟨S| ⊗ |nuc_ground⟩
    nuc_ground = qt.basis(2, 0)
    rho0_ee = _singlet_dm_ee()
    if n_nuc > 0:
        nuc_state = nuc_ground
        for _ in range(n_nuc - 1):
            nuc_state = qt.tensor(nuc_state, nuc_ground)
        rho0 = qt.tensor(rho0_ee, nuc_state * nuc_state.dag())
    else:
        rho0 = rho0_ee

    rho_vec = rho0.full().reshape(-1)
    dim = rho_vec.size

    # Time propagation via matrix exponential
    t_arr = np.linspace(0, t_max, n_steps)
    dt = t_max / n_steps
    U = expm(L * dt)

    P_S_mat = P_S.full()
    P_T_mat = P_T.full()

    P_St = np.zeros(n_steps)
    P_Tt = np.zeros(n_steps)
    orig_s = rho0.shape
    rv = rho_vec.copy()
    for i in range(n_steps):
        rm = rv.reshape(orig_s)
        P_St[i] = np.real(np.trace(P_S_mat @ rm))
        P_Tt[i] = np.real(np.trace(P_T_mat @ rm))
        rv = U @ rv

    # Yields: normalize to handle ≤0.5% numerical overshoot
    phi_S = k_S * np.trapezoid(P_St, t_arr)
    phi_T = k_T * np.trapezoid(P_Tt, t_arr)
    total = phi_S + phi_T
    if total > 1.0:
        phi_S /= total
        phi_T /= total
        total = 1.0
    phi_escape = 1.0 - total

    return {
        'B_mT': B_mT,
        'phi_S': phi_S,
        'phi_T': phi_T,
        'phi_escape': phi_escape,
        't_arr': t_arr,
        'P_S_arr': P_St,
        'P_T_arr': P_Tt,
        'n_nuc': n_nuc,
        'dim': dim,
    }


def radical_concentration(phi_escape, young_conc_ref=2e-6, phi_escape_ref=0.003):
    """
    Map escaped radical fraction to free radical concentration [R•](M).

    Calibrated against aging model: [R•]_young ≈ 2 μM at Φ_escape ≈ 0.003.

    [R•] = Φ_escape × (young_conc_ref / phi_escape_ref)
         = Φ_escape × C_scale

    This preserves the MFE shape while producing biologically
    meaningful absolute concentrations.

    Parameters
    ----------
    phi_escape : float
        Escaped radical fraction (0-1).
    young_conc_ref : float
        Reference young concentration [M] (default 2 μM).
    phi_escape_ref : float
        Reference escape yield for calibration (default 0.003).

    Returns
    -------
    [R•] : float
        Free radical concentration [M].
    """
    C_scale = young_conc_ref / phi_escape_ref
    return phi_escape * C_scale


def field_sweep_yields(B_range, k_S=0.003, k_T=0.0003, g_A=2.004, g_B=2.002,
                       J=0.0, hfc_A=None, hfc_B=None,
                       young_conc_ref=2e-6, phi_escape_ref=0.003):
    """
    Compute radical yield and concentration across a range of B fields.
    """
    if hfc_A is None: hfc_A = [50.0]
    if hfc_B is None: hfc_B = [15.0]

    n = len(B_range)
    phi_S = np.zeros(n)
    phi_T = np.zeros(n)
    phi_escape = np.zeros(n)
    concentrations = np.zeros(n)

    for i, B in enumerate(B_range):
        r = compute_radical_yield(B, k_S, k_T, g_A=g_A, g_B=g_B, J=J,
                                  hfc_A=hfc_A, hfc_B=hfc_B)
        phi_S[i] = r['phi_S']
        phi_T[i] = r['phi_T']
        phi_escape[i] = r['phi_escape']
        concentrations[i] = radical_concentration(r['phi_escape'],
                                                   young_conc_ref, phi_escape_ref)

    return {
        'B_range': B_range,
        'phi_S': phi_S,
        'phi_T': phi_T,
        'phi_escape': phi_escape,
        'concentrations': concentrations
    }
