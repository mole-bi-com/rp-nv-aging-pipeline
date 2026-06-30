"""
NV Center Biosensing Module
=============================

Models NV center T₁ relaxometry response to free radical concentration.

Physics chain:
  Free radicals [R•] → Magnetic field fluctuations → NV spin relaxation
    → T₁ shortening → ODMR contrast change → Detectable signal

Key relationship:
  1/T₁([R•]) = 1/T₁⁰ + Γ_radical([R•])

  where Γ_radical([R•]) = η_radical × D_diff × [R•]

References:
  - Steinert et al., Nat. Commun. 2013 — NV T1 detection of radicals
  - Hall et al., Rep. Prog. Phys. 2016 — intracellular NV sensing
  - Barry et al., Rev. Mod. Phys. 2020 — comprehensive NV review
  - Zhang & Hammel, Annu. Rev. Mater. Res. 2021 — T1 relaxometry
"""

import numpy as np
from scipy import constants

# ─── Physical constants ────────────────────────────────────────────────
GAMMA_E = 1.76085963023e11       # Electron gyromagnetic ratio [rad/s/T]
GAMMA_E_MHZ = 28.0247            # e- gyromagnetic ratio [MHz/mT]
MU_0 = 4 * np.pi * 1e-7          # Vacuum permeability [T·m/A]
HBAR = 1.054571817e-34           # Reduced Planck constant [J·s]
MU_B = 9.274009994e-24           # Bohr magneton [J/T]
H_PLANCK = 6.62607015e-34         # Planck constant [J·s]
N_A = 6.02214076e23               # Avogadro constant


def t1_vs_radical_concentration(concentrations, T1_0=2e-3,
                                 radical_relaxivity=1e8,
                                 D_diff=2e-9):
    """
    Compute NV T1 relaxation time as a function of radical concentration.

    Model:
      1/T₁([R•]) = 1/T₁⁰ + Γ_radical

      Γ_radical = η_radical × [R•]

    where η_radical includes the radical magnetic moment,
    diffusion correlation time, and NV-radical coupling geometry.

    Parameters
    ----------
    concentrations : array_like
        Free radical concentrations [M].
    T1_0 : float
        Baseline NV T1 at zero radicals [s] (default 2 ms).
    radical_relaxivity : float
        Relaxivity coefficient [(M·s)⁻¹].
        Physically: η = (μ₀γ_eℏ/4π)² × τ_c × (μ_eff²) × n_spins
        Empirically: ~1e4-1e6 across published studies.
    D_diff : float
        Diffusion constant of radicals [m²/s] (default 2e-9).

    Returns
    -------
    dict with keys: concentrations, T1, T1_inv, tau_c, gamma_radical
    """
    conc = np.asarray(concentrations, dtype=float)

    # Diffusion correlation time (estimated)
    # τ_c ≈ r² / (6D) where r ≈ NV depth ~10 nm
    r_nv = 10e-9  # NV depth [m]
    tau_c = r_nv**2 / (6 * D_diff)

    # Radical-induced relaxation rate
    # Γ_radical = relaxivity × [R•]
    gamma_radical = radical_relaxivity * conc

    # Total relaxation rate
    T1_inv = 1.0 / T1_0 + gamma_radical
    T1 = 1.0 / T1_inv

    return {
        'concentrations': conc,
        'T1': T1,
        'T1_inv': T1_inv,
        'tau_c': tau_c,
        'gamma_radical': gamma_radical,
        'T1_0': T1_0,
    }


def odmr_contrast_vs_t1(T1_values, T1_ref=2e-3, C0=0.3, alpha=0.5):
    """
    Model ODMR contrast as a function of T1.

    Simple empirical model:
      C(T₁) = C₀ × (T₁ / T₁_ref)^α

    where C₀ is the ODMR contrast at T₁_ref.
    Shorter T₁ → faster relaxation → reduced ODMR contrast.

    Parameters
    ----------
    T1_values : array_like
        T1 relaxation times [s].
    T1_ref : float
        Reference T1 [s] (default 2 ms).
    C0 : float
        ODMR contrast at T1_ref (default 0.3 = 30%).
    alpha : float
        Power-law exponent (default 0.5).

    Returns
    -------
    contrast : ndarray
        ODMR contrast (0-1).
    """
    T1 = np.asarray(T1_values, dtype=float)
    contrast = C0 * (T1 / T1_ref) ** alpha
    # Physical limit: contrast cannot exceed C0 by much
    return np.clip(contrast, 0, C0 * 1.2)


def nv_sensitivity(T1, T2_prime=1e-3, C=0.03, photon_rate=1e6):
    """
    Compute NV magnetometry sensitivity.

    DC sensitivity (T1-limited):
      η_DC ≈ 1 / (γ_e × C × √(n_photon × T₁))

    AC sensitivity (T2-limited):
      η_AC ≈ 1 / (γ_e × C × √(n_photon × T₂'))

    Parameters
    ----------
    T1 : float
        Longitudinal relaxation time [s].
    T2_prime : float
        Inhomogeneous dephasing time [s].
    C : float
        ODMR contrast (electronic).
    photon_rate : float
        Photon detection rate [Hz].

    Returns
    -------
    eta_dc, eta_ac : float
        DC and AC sensitivities [T/√Hz].
    """
    n_photon = photon_rate
    gamma_e = GAMMA_E  # rad/s/T

    eta_dc = 1.0 / (gamma_e * C * np.sqrt(n_photon * T1))
    eta_ac = 1.0 / (gamma_e * C * np.sqrt(n_photon * T2_prime))

    return eta_dc, eta_ac


def signal_to_noise(T1, T1_ref, C0=0.03, photon_rate=1e6,
                    t_avg=1.0, nv_count=1):
    """
    Signal-to-noise ratio for radical detection via T1 change.

    SNR = ΔC / σ_C

    where ΔC = C(T₁) - C(T₁_ref) is the contrast change
    and σ_C ≈ 1/(C√(n_photon × t_avg)) × √(2) is the measurement noise.

    Parameters
    ----------
    T1 : float
        NV T1 in presence of radicals [s].
    T1_ref : float
        Baseline NV T1 [s].
    C0 : float
        ODMR contrast at T1_ref.
    photon_rate : float
        Photon detection rate per NV [Hz].
    t_avg : float
        Measurement averaging time [s].
    nv_count : int
        Number of NV centers used (ensemble averaging).

    Returns
    -------
    dict with delta_C, noise, SNR, and derived values.
    """
    C_ref = odmr_contrast_vs_t1(np.array([T1_ref]), T1_ref, C0)[0]
    C = odmr_contrast_vs_t1(np.array([T1]), T1_ref, C0)[0]
    delta_C = C - C_ref

    # Shot noise limited sensitivity
    n_photons = photon_rate * t_avg * nv_count
    if n_photons <= 0:
        noise = 1e10
    else:
        noise = 1.0 / (C_ref * np.sqrt(n_photons))

    SNR = abs(delta_C) / noise if noise > 0 else 0

    return {
        'C_ref': C_ref,
        'C': C,
        'delta_C': delta_C,
        'noise': noise,
        'SNR': SNR,
        't_avg': t_avg,
        'nv_count': nv_count
    }


def t1_relaxation_curve(t_values, T1, contrast=1.0):
    """
    T1 relaxation curve: P(ms=0) vs time after laser polarization.

    P₀(t) = 1 - exp(-t / T₁)

    Parameters
    ----------
    t_values : array_like
        Time after polarization [s].
    T1 : float
        T1 relaxation time [s].
    contrast : float
        ODMR contrast scaling.

    Returns
    -------
    P0 : ndarray
        Population in ms=0 state.
    """
    t = np.asarray(t_values, dtype=float)
    P0 = contrast * (1 - np.exp(-t / T1))
    return P0
