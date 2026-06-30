"""
Radical Pair Module (v2 — with explicit escape pathway)
=========================================================

Simulates FADH•/Trp• radical pair dynamics with:
- Correct HFC values from literature (Solov'yov 2014)
- Explicit cage escape pathway: -k_esc/2 {I, ρ}
- Δg mechanism for field-dependent S-T mixing

HFC sources:
  FADH• N5: 97 MHz = 0.401 μeV (Kowalczyk 2009, ENDOR)
  FADH• N10: 52 MHz = 0.215 μeV
  TrpH⁺ Hβ1: 67 MHz = 0.277 μeV

References:
  - Timmel et al., Chem. Phys. Lett. 1998 — RP + escape
  - Solov'yov et al., Biophys. J. 2014 — FADH• HFCs
  - Lee et al., APL Quantum 2024 — quantum RP simulation
  - Maeda et al., Nature 2008 — cryptochrome MFE
"""

import numpy as np
import qutip as qt
from scipy.integrate import solve_ivp
from scipy.linalg import expm

# ─── Physical constants ────────────────────────────────────────────────
MU_B_MUEV = 57.884   # μeV/T

# ─── Operators (expanded to full Hilbert space) ────────────────────────
def _singlet_rho_ee():
    up, dn = qt.basis(2, 0), qt.basis(2, 1)
    S = (qt.tensor(up, dn) - qt.tensor(dn, up)) / np.sqrt(2)
    return S * S.dag()

def _triplet_rho_ee():
    up, dn = qt.basis(2, 0), qt.basis(2, 1)
    tp = qt.tensor(up, up); t0 = (qt.tensor(up, dn)+qt.tensor(dn, up))/np.sqrt(2); tm = qt.tensor(dn, dn)
    return tp*tp.dag() + t0*t0.dag() + tm*tm.dag()

def _expand(rho_ee, nuc_dm=None):
    """Expand electron-space operator to include nuclear spins."""
    if nuc_dm is None:
        return rho_ee
    return qt.tensor(rho_ee, nuc_dm)


# ─── Hamiltonian ───────────────────────────────────────────────────────
def build_hamiltonian(B_mT, hfc_A, hfc_B, g_A=2.004, g_B=2.002, J=0.0):
    """
    Full RP Hamiltonian: H = H_Z + H_HF + H_Ex

    Layout: [e1, e2, nuc1_A, ..., nucN_B]
    """
    n_nuc = len(hfc_A) + len(hfc_B)
    sx, sy, sz = 0.5 * qt.sigmax(), 0.5 * qt.sigmay(), 0.5 * qt.sigmaz()
    nuc_ids = [qt.identity(2) for _ in range(n_nuc)]
    H = 0 * qt.tensor(*([qt.identity(2)] * (2 + n_nuc)))

    # Zeeman (z-only, with Δg)
    B_T = B_mT * 1e-3
    H += MU_B_MUEV * B_T * g_A * qt.tensor(sz, qt.identity(2), *nuc_ids)
    H += MU_B_MUEV * B_T * g_B * qt.tensor(qt.identity(2), sz, *nuc_ids)

    # Hyperfine for radical A
    for n_idx, a in enumerate(hfc_A):
        for S_a, I_a in zip([sx, sy, sz], [sx, sy, sz]):
            ops = [S_a, qt.identity(2)]
            for j in range(n_nuc):
                ops.append(I_a if j == n_idx else qt.identity(2))
            H += a * qt.tensor(*ops)

    # Hyperfine for radical B
    offset = len(hfc_A)
    for n_idx, a in enumerate(hfc_B):
        actual = offset + n_idx
        for S_a, I_a in zip([sx, sy, sz], [sx, sy, sz]):
            ops = [qt.identity(2), S_a]
            for j in range(n_nuc):
                ops.append(I_a if j == actual else qt.identity(2))
            H += a * qt.tensor(*ops)

    # Exchange
    if abs(J) > 1e-12:
        s1 = [qt.tensor(sx, qt.identity(2), *nuc_ids), 
              qt.tensor(sy, qt.identity(2), *nuc_ids),
              qt.tensor(sz, qt.identity(2), *nuc_ids)]
        s2 = [qt.tensor(qt.identity(2), sx, *nuc_ids),
              qt.tensor(qt.identity(2), sy, *nuc_ids),
              qt.tensor(qt.identity(2), sz, *nuc_ids)]
        S1S2 = s1[0]*s2[0] + s1[1]*s2[1] + s1[2]*s2[2]
        ident = qt.tensor(qt.identity(2), qt.identity(2), *nuc_ids)
        H += -J * (2 * S1S2 + 0.5 * ident)

    return H, n_nuc


# ─── Yield Computation ────────────────────────────────────────────────
def compute_yields(B_mT, hfc_A, hfc_B, k_S=0.003, k_T=0.0003, k_esc=0.01,
                   g_A=2.004, g_B=2.002, J=0.0,
                   t_max=5000.0, n_steps=800):
    """
    Compute singlet, triplet, and escaped yields.

    L[ρ] = -i[H,ρ] - k_S/2{P_S,ρ} - k_T/2{P_T,ρ} - k_esc/2{I,ρ}
    Φ_S = k_S ∫ Tr[P_S ρ] dt
    Φ_T = k_T ∫ Tr[P_T ρ] dt
    Φ_esc = k_esc ∫ Tr[ρ] dt
    """
    H, n_nuc = build_hamiltonian(B_mT, hfc_A, hfc_B, g_A, g_B, J)

    # Nuclear DM (ground state)
    nuc_gs = qt.tensor(*([qt.basis(2, 0)] * n_nuc)) if n_nuc > 0 else None
    nuc_dm = (nuc_gs * nuc_gs.dag()) if n_nuc > 0 else None

    # Projectors
    P_S = _expand(_singlet_rho_ee(), nuc_dm) if n_nuc > 0 else _singlet_rho_ee()
    P_T = _expand(_triplet_rho_ee(), nuc_dm) if n_nuc > 0 else _triplet_rho_ee()
    I_full = qt.tensor(*([qt.identity(2)] * (2 + n_nuc)))

    # Liouvillian
    L = -1j * (qt.spre(H) - qt.spost(H))
    if k_S > 0: L += -k_S/2 * (qt.spre(P_S) + qt.spost(P_S))
    if k_T > 0: L += -k_T/2 * (qt.spre(P_T) + qt.spost(P_T))
    if k_esc > 0: L += -k_esc/2 * (qt.spre(I_full) + qt.spost(I_full))

    # Sparse Liouvillian for ODE
    L_sp = L.data.as_scipy()

    # Initial state
    rho0 = _expand(_singlet_rho_ee(), nuc_dm) if nuc_dm is not None else _singlet_rho_ee()
    rho_vec = rho0.full().reshape(-1)
    orig_shape = rho0.shape

    # ODE integration
    t_arr = np.linspace(0, t_max, n_steps)
    def d_rho(t, y):
        return L_sp @ y

    sol = solve_ivp(d_rho, [0, t_max], rho_vec.astype(complex),
                    method='DOP853', t_eval=t_arr,
                    rtol=1e-7, atol=1e-9, max_step=t_max/10)

    if not sol.success:
        sol = solve_ivp(d_rho, [0, t_max], rho_vec.astype(complex),
                        method='RK45', t_eval=t_arr, rtol=1e-6, atol=1e-8)

    P_S_mat, P_T_mat = P_S.full(), P_T.full()
    nt = len(sol.t)
    ps, pt = np.zeros(nt), np.zeros(nt)
    tr = np.zeros(nt)

    for i in range(nt):
        rm = sol.y[:, i].reshape(orig_shape)
        ps[i] = np.real(np.trace(P_S_mat @ rm))
        pt[i] = np.real(np.trace(P_T_mat @ rm))
        tr[i] = np.real(np.trace(rm))

    phi_S = k_S * np.trapz(ps, sol.t)
    phi_T = k_T * np.trapz(pt, sol.t)
    phi_esc = k_esc * np.trapz(tr, sol.t)

    # Normalize
    total = phi_S + phi_T + phi_esc
    if total > 1.001:
        phi_S, phi_T, phi_esc = phi_S/total, phi_T/total, phi_esc/total

    return phi_S, phi_T, phi_esc, sol.t, ps, pt, tr, n_nuc


def field_sweep(B_range, hfc_A=None, hfc_B=None, k_S=0.003, k_T=0.0003, k_esc=0.01,
                g_A=2.004, g_B=2.002):
    """Compute yields across B field range."""
    if hfc_A is None: hfc_A = [0.40]
    if hfc_B is None: hfc_B = [0.28]

    n = len(B_range)
    phi_S, phi_T, phi_esc = np.zeros(n), np.zeros(n), np.zeros(n)
    for i, B in enumerate(B_range):
        r = compute_yields(B, hfc_A, hfc_B, k_S, k_T, k_esc, g_A, g_B)
        phi_S[i], phi_T[i], phi_esc[i] = r[0], r[1], r[2]
    return {'B_range': B_range, 'phi_S': phi_S, 'phi_T': phi_T, 'phi_esc': phi_esc}


def radical_concentration(phi_esc, young_conc_ref=2e-6, phi_escape_ref=0.003):
    """Map escaped yield to [R•]."""
    return phi_esc * young_conc_ref / phi_escape_ref
