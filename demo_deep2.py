#!/usr/bin/env python3
"""
======================================================================
  Deep 2 — Radical Pair → NV → Aging Pipeline
  Complete Biosensing Integration for Oxidative Stress Biomarker
======================================================================

  6 Phases:
    P1: RP Escape Yield → Free Radical Concentration [R•]
    P2: [R•] → NV T1 Relaxometry Response
    P3: Mitochondrial Aging — Young vs Aged [R•] Trajectory
    P4: Detection Feasibility — SNR & Minimum Detectable
    P5: ML Condition Mapping — NV features → Diagnosis
    P6: Full Pipeline Publication Composite

  Author: mole-bi-com
  Time estimate: 1-3 minutes (depending on sklear availability)
======================================================================
"""

import sys
import os
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'rp_nv_aging'))

from engine.rp_module import (
    compute_yields as compute_radical_yield, field_sweep as field_sweep_yields,
    radical_concentration
)
from engine.nv_module import (
    t1_vs_radical_concentration, signal_to_noise, nv_sensitivity
)
from engine.aging_model import (
    age_to_params, radical_steady_state, simulate_aging_timecourse,
    simulate_oxidative_burden_test, condition_label
)
from engine.ml_mapper import (
    generate_training_data, train_classifier, t1_to_features,
    predict_condition
)
from engine.visualization import (
    plot_phase1_rp_yields, plot_phase2_nv_response,
    plot_phase3_aging, plot_phase4_detection,
    plot_phase5_ml, plot_phase5_confusion_matrix,
    plot_phase6_pipeline
)

FIG_DIR = os.path.join(os.path.dirname(__file__), 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════
def banner():
    print("=" * 64)
    print("  DEEP 2 — Radical Pair → NV → Aging Pipeline")
    print("  Complete Biosensing Integration")
    print("=" * 64)


def timer(func):
    def wrapper(*args, **kwargs):
        t0 = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - t0
        print(f"  ⏱  {func.__name__}: {elapsed:.1f}s")
        return result
    return wrapper


# ══════════════════════════════════════════════════════════════════════
@timer
def phase_1_rp_yields():
    """
    Phase 1: Compute RP escape yield and free radical concentration
    across the geomagnetic field range (0-200 μT).
    """
    print("\n" + "=" * 50)
    print("  PHASE 1: RP Escape → Free Radical Concentration")
    print("=" * 50)

    # Geomagnetic field sweep: 0 to 200 μT (0 to 0.2 mT)
    B_range = np.linspace(0, 0.2, 100)

    rp_data = field_sweep_yields(
        B_range, hfc_A=[0.40], hfc_B=[0.28],
        k_S=0.003, k_T=0.0003, k_esc=0.01,
        g_A=2.004, g_B=2.002
    )

    # Compute [R•] from escaped yield
    conc = radical_concentration(rp_data['phi_esc'], young_conc_ref=2e-6, phi_escape_ref=0.003)
    rp_data['concentrations'] = conc
    # Visualization expects 'phi_escape' keys
    rp_data['phi_escape'] = rp_data['phi_esc']

    print(f"  B range: 0 – {B_range[-1]*1e3:.0f} μT")
    print(f"  Mean escape yield: {rp_data['phi_esc'].mean():.4f}")
    print(f"  Mean [R•]: {conc.mean()*1e6:.3f} μM")
    print(f"  B=0:   Φ_esc={rp_data['phi_esc'][0]:.4f}, "
          f"[R•]={conc[0]*1e6:.3f} μM")
    print(f"  B=50μT: Φ_esc={rp_data['phi_esc'][25]:.4f}, "
          f"[R•]={conc[25]*1e6:.3f} μM")

    path = plot_phase1_rp_yields(rp_data, FIG_DIR)
    print(f"  Saved: {path}")
    return rp_data


@timer
def phase_2_nv_response():
    """
    Phase 2: NV T1 relaxometry response to radical concentration.
    """
    print("\n" + "=" * 50)
    print("  PHASE 2: NV T₁ Relaxometry Response")
    print("=" * 50)

    # Biologically relevant [R•] range: 0.01 - 100 μM
    concentrations = np.logspace(-8, -4, 100)  # 0.01 μM to 100 μM

    t1_data = t1_vs_radical_concentration(
        concentrations, T1_0=2e-3, radical_relaxivity=1e8, D_diff=2e-9
    )

    print(f"  [R•] range: {concentrations[0]*1e6:.3f} – {concentrations[-1]*1e6:.1f} μM")
    print(f"  Baseline T₁₀ = {t1_data['T1_0']*1e3:.2f} ms")
    print(f"  T₁(@ 1 μM):  {np.interp(1e-6, concentrations, t1_data['T1'])*1e3:.2f} ms")
    print(f"  T₁(@ 10 μM): {np.interp(1e-5, concentrations, t1_data['T1'])*1e3:.2f} ms")
    print(f"  T₁(@ 50 μM): {np.interp(5e-5, concentrations, t1_data['T1'])*1e3:.2f} ms")
    print(f"  τ_c (diffusion): {t1_data['tau_c']*1e6:.2f} μs")

    path = plot_phase2_nv_response(t1_data, FIG_DIR)
    print(f"  Saved: {path}")
    return t1_data


@timer
def phase_3_aging():
    """
    Phase 3: Mitochondrial aging — [R•] over human lifespan.
    """
    print("\n" + "=" * 50)
    print("  PHASE 3: Mitochondrial Aging & Oxidative Stress")
    print("=" * 50)

    # Lifespan simulation: age 20 to 90
    years = np.linspace(20, 90, 200)

    aging_data = simulate_aging_timecourse(
        years, uv_daily=1.5, light_daily=1e-6, noise_seed=42
    )

    young_r = aging_data['radical_concentration'][0] * 1e6
    mid_r = aging_data['radical_concentration'][len(years)//2] * 1e6
    old_r = aging_data['radical_concentration'][-1] * 1e6
    peak_r = aging_data['radical_concentration'].max() * 1e6

    print(f"  Age 20: [R•] = {young_r:.2f} μM")
    print(f"  Age 50: [R•] = {mid_r:.2f} μM")
    print(f"  Age 90: [R•] = {old_r:.2f} μM")
    print(f"  Peak:   [R•] = {peak_r:.2f} μM")
    print(f"  Ratio (old/young): {old_r/young_r:.1f}×")

    # Oxidative burden test at 4 ages
    ages_test = [25, 50, 70, 80]
    light_ramp = np.logspace(-2, 2, 50)
    age_profiles = []
    for age in ages_test:
        profile = simulate_oxidative_burden_test(age, light_ramp)
        age_profiles.append(profile)

    burden_data = {
        'all_profiles': age_profiles,
        'ages_tested': ages_test,
    }

    path = plot_phase3_aging(aging_data, burden_data, FIG_DIR)
    print(f"  Saved: {path}")

    return {
        'aging_data': aging_data,
        'burden_data': burden_data,
    }


@timer
def phase_4_detection(t1_data):
    """
    Phase 4: Detection feasibility — SNR and minimum detectable [R•].
    """
    print("\n" + "=" * 50)
    print("  PHASE 4: Detection Feasibility")
    print("=" * 50)

    concentrations = t1_data['concentrations']
    T1 = t1_data['T1']
    T1_0 = t1_data['T1_0']

    snr_data = {}
    nv_counts = [1, 10, 100, 1000]

    for nv_count in nv_counts:
        snr_vals = np.zeros(len(concentrations))
        for i, (c, t1) in enumerate(zip(concentrations, T1)):
            result = signal_to_noise(t1, T1_0, C0=0.03,
                                      photon_rate=1e6, t_avg=1.0,
                                      nv_count=nv_count)
            snr_vals[i] = result['SNR']
        snr_data[f'snr_vs_conc_{nv_count}'] = {
            'concentrations': concentrations,
            'SNR': snr_vals,
        }
        # SNR at 1 μM and 10 μM
        snr_1uM = np.interp(1e-6, concentrations, snr_vals)
        snr_10uM = np.interp(1e-5, concentrations, snr_vals)
        print(f"  {nv_count:4d} NV: SNR(1μM)={snr_1uM:.2f}, SNR(10μM)={snr_10uM:.2f}")

    # Minimum detectable concentration vs averaging time
    t_avg_range = np.logspace(-3, 3, 100)
    min_detectable = {'t_avg': t_avg_range}

    for nv_count in nv_counts:
        min_conc = np.zeros(len(t_avg_range))
        for j, t_avg in enumerate(t_avg_range):
            # Binary search for SNR = 3 threshold
            test_conc = np.logspace(-9, -4, 500)
            test_T1_data = t1_vs_radical_concentration(
                test_conc, T1_0, radical_relaxivity=1e8
            )
            test_T1 = test_T1_data['T1']
            test_snr = np.zeros(len(test_conc))
            for k, (c, t1) in enumerate(zip(test_conc, test_T1)):
                result = signal_to_noise(t1, T1_0, C0=0.03,
                                          photon_rate=1e6, t_avg=t_avg,
                                          nv_count=nv_count)
                test_snr[k] = result['SNR']
            # Find where SNR crosses 3
            above_3 = test_snr >= 3
            if np.any(above_3):
                min_conc[j] = test_conc[above_3][0]
            else:
                min_conc[j] = test_conc[-1] * 10  # Beyond range
        min_detectable[f'min_conc_{nv_count}'] = min_conc

        min_1s = np.interp(1.0, t_avg_range, min_conc)
        print(f"  {nv_count:4d} NV: min [R•] (1s avg) = {min_1s*1e6:.3f} μM")

    snr_data['min_detectable'] = min_detectable

    path = plot_phase4_detection(snr_data, FIG_DIR)
    print(f"  Saved: {path}")

    return snr_data


@timer
def phase_5_ml():
    """
    Phase 5: ML condition mapping from NV features.
    """
    print("\n" + "=" * 50)
    print("  PHASE 5: ML Condition Mapping")
    print("=" * 50)

    # Generate training data
    X, y, condition_names = generate_training_data(
        n_samples=400, noise_level=0.08, rng_seed=42
    )

    print(f"  Training samples: {len(y)}")
    print(f"  Feature dimensions: {X.shape[1]}")
    print(f"  Classes: {len(np.unique(y))}")

    for label, name in enumerate(condition_names):
        n = np.sum(y == label)
        print(f"    Class {label}: {name} — {n} samples")

    # Train classifier
    model, report = train_classifier(X, y)

    accuracy = report.get('accuracy', 0) * 100
    train_acc = report.get('train_accuracy', 0) * 100
    print(f"\n  Train accuracy: {train_acc:.1f}%")
    print(f"  Test accuracy:  {accuracy:.1f}%")

    importances = report.get('feature_importances', [])
    if len(importances) > 0:
        fnames = report.get('feature_names', ['F1', 'F2', 'F3', 'F4'])
        print(f"  Feature importances:")
        for name, imp in zip(fnames, importances):
            print(f"    {name}: {imp*100:.1f}%")

    # Test prediction for a few scenarios
    test_cases = [
        ('Young healthy', np.array([0.98, -0.02, 0.99, 0.97])),
        ('Aged', np.array([0.42, -0.58, 0.62, 0.55])),
        ('Disease', np.array([0.18, -0.82, 0.35, 0.28])),
    ]
    print(f"\n  Test predictions:")
    for desc, features in test_cases:
        pred = predict_condition(model, features)
        print(f"    {desc:20s} → {condition_names[pred]}")

    path = plot_phase5_ml(report, FIG_DIR)
    print(f"  Saved: {path}")

    path2 = plot_phase5_confusion_matrix(report, FIG_DIR)
    print(f"  Saved: {path2}")

    return report


@timer
def phase_6_pipeline(all_data):
    """
    Phase 6: Full pipeline publication composite figure.
    """
    print("\n" + "=" * 50)
    print("  PHASE 6: Pipeline Publication Figure")
    print("=" * 50)

    path = plot_phase6_pipeline(all_data, FIG_DIR)
    print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    banner()
    t_start = time.time()

    # Phase 1
    rp_data = phase_1_rp_yields()

    # Phase 2
    t1_data = phase_2_nv_response()

    # Phase 3
    p3_data = phase_3_aging()

    # Phase 4 (depends on T1 data)
    snr_data = phase_4_detection(t1_data)

    # Phase 5
    ml_report = phase_5_ml()

    # Phase 6 — collect all data
    all_data = {
        'rp_data': rp_data,
        't1_data': t1_data,
        'aging_data': p3_data['aging_data'],
        'burden_data': p3_data['burden_data'],
        'snr_data': snr_data,
        'ml_report': ml_report,
    }
    phase_6_pipeline(all_data)

    total = time.time() - t_start
    print("\n" + "=" * 64)
    print(f"  ✅ DEEP 2 COMPLETE — Total time: {total:.0f}s ({total/60:.1f} min)")
    print("=" * 64)

    print("\n  Generated figures:")
    for f in sorted(os.listdir(FIG_DIR)):
        size = os.path.getsize(os.path.join(FIG_DIR, f)) / 1024
        print(f"    {f:<45s} {size:.1f} KB")
