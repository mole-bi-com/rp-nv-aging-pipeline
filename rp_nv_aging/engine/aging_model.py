"""
Mitochondrial Aging & Oxidative Stress Model
==============================================

Connects biological age to free radical concentration via a
mitochondrial oxidative stress model.

Core assumptions:
  - Age → mitochondrial dysfunction → increased ROS leakage
  - ROS leakage → free radical concentration [R•]
  - Antioxidant capacity decreases with age
  - UV/blue light exposure drives RP photoactivation

Model parameters calibrated to published data:
  - Young (20-30): [R•]_baseline ≈ 0.1-1 μM (Sohal & Orr 2012)
  - Aged (60-80):  [R•]_baseline ≈ 1-10 μM (Harman 1956/2003)
  - Stressed:      [R•] up to 50-100 μM local (induction)

Reference:
  - Sohal & Orr, Free Radic. Biol. Med. 2012 — mitochondrial aging
  - Harman, J. Gerontol. 1956 — free radical theory of aging
  - Balaban et al., Cell 2005 — mitochondria and ROS
  - Murphy, Biochem. J. 2009 — mitochondrial ROS sources
"""

import numpy as np


# ─── Age-dependent parameters ──────────────────────────────────────────
# Reference values for human cortical tissue / skin fibroblasts
REF_PARAMS = {
    'young': {
        'age_range': [20, 35],
        'ros_baseline': 0.3e-6,       # [M] — ~300 nM baseline
        'antioxidant_capacity': 0.8,   # 0-1 scale (1 = perfect)
        'mito_efficiency': 0.95,       # 0-1 scale (1 = perfect)
        'uv_sensitivity': 1.0,         # relative UV → RP activation
        'repair_rate': 1e-3,           # radical repair rate [1/ns]
        'description': 'Healthy young mitochondria'
    },
    'middle': {
        'age_range': [40, 55],
        'ros_baseline': 1.0e-6,       # [M] — ~1 μM
        'antioxidant_capacity': 0.5,
        'mito_efficiency': 0.8,
        'uv_sensitivity': 1.3,
        'repair_rate': 5e-4,
        'description': 'Age-related decline beginning'
    },
    'aged': {
        'age_range': [60, 80],
        'ros_baseline': 3.0e-6,       # [M] — ~3 μM
        'antioxidant_capacity': 0.25,
        'mito_efficiency': 0.6,
        'uv_sensitivity': 1.8,
        'repair_rate': 2e-4,
        'description': 'Significant mitochondrial dysfunction'
    },
    'disease': {
        'age_range': [60, 80],
        'ros_baseline': 10.0e-6,      # [M] — ~10 μM
        'antioxidant_capacity': 0.1,
        'mito_efficiency': 0.3,
        'uv_sensitivity': 2.5,
        'repair_rate': 5e-5,
        'description': 'Neurodegenerative / metabolic disease'
    }
}


def age_to_params(age):
    """
    Interpolate biological parameters for a specific age.

    Uses linear interpolation between young→middle→aged reference states.
    Extrapolates disease state at extreme ages.

    Parameters
    ----------
    age : float
        Biological age in years.

    Returns
    -------
    params : dict
        Interpolated parameters at this age.
    """
    ages = np.array([27, 47, 70, 80])
    refs = [REF_PARAMS['young'], REF_PARAMS['middle'],
            REF_PARAMS['aged'], REF_PARAMS['disease']]

    params = {}
    keys = ['ros_baseline', 'antioxidant_capacity', 'mito_efficiency',
            'uv_sensitivity', 'repair_rate']
    for key in keys:
        vals = [r[key] for r in refs]
        params[key] = float(np.interp(age, ages, vals))

    params['age'] = age
    return params


def radical_steady_state(params, uv_exposure=0.0, light_intensity=1e-6):
    """
    Compute steady-state [R•] given biological state and light exposure.

    Model:
      [R•]_ss = [R•]_baseline
                 + k_photo × Φ_escape(light, B) × I_light × (1 - antiox)
                 + k_stress × (1 - mito_efficiency)

    where:
      - [R•]_baseline: age-dependent ROS baseline
      - k_photo: photo-induced RP contribution
      - I_light: light intensity [mol/s]
      - antiox: antioxidant capacity (0-1)
      - mito_efficiency: mitochondrial efficiency (0-1)

    Parameters
    ----------
    params : dict
        Age-interpolated biological parameters.
    uv_exposure : float
        UV exposure index (0-10 scale).
    light_intensity : float
        Photoactivation light intensity.

    Returns
    -------
    [R•]_ss : float
        Steady-state radical concentration [M].
    """
    baseline = params['ros_baseline']

    # Photo-induced radical production
    # Stronger effect when antioxidant capacity is low
    k_photo = 5e-6  # max photo-induced [R•] increase [M]
    photo_contribution = (k_photo * light_intensity / 1e-6
                          * (1 - params['antioxidant_capacity'])
                          * (1 + 0.3 * uv_exposure))

    # Mitochondrial leakage contribution
    k_stress = 2e-6  # max mito-stress induced [R•] [M]
    mito_contribution = k_stress * (1 - params['mito_efficiency'])

    total = baseline + photo_contribution + mito_contribution
    return max(0, total)


def simulate_aging_timecourse(years_range, uv_daily=1.0,
                              light_daily=1e-6, noise_seed=42):
    """
    Simulate [R•] trajectory over a lifespan.

    Parameters
    ----------
    years_range : array_like
        Age values to evaluate [years].
    uv_daily : float
        Daily UV exposure index.
    light_daily : float
        Daily photoactivation.
    noise_seed : int
        Seed for physiological noise.

    Returns
    -------
    dict with ages, radical_concentration, params_at_each_age.
    """
    ages = np.asarray(years_range)
    rng = np.random.RandomState(noise_seed)

    radicals = np.zeros(len(ages))
    params_list = []
    for i, age in enumerate(ages):
        p = age_to_params(age)
        r = radical_steady_state(p, uv_daily, light_daily)
        # Add physiological noise (10% of mean)
        r *= (1 + 0.1 * rng.randn())
        radicals[i] = max(0, r)
        params_list.append(p)

    return {
        'ages': ages,
        'radical_concentration': radicals,
        'params': params_list
    }


def simulate_oxidative_burden_test(age, light_ramp=np.logspace(-2, 2, 50)):
    """
    Simulate an 'oxidative burden test' — [R•] response to increasing light.

    This mimics a clinical diagnostic: shine light on tissue and measure
    the NV T1 response. Different ages/diseases show different response curves.

    Parameters
    ----------
    age : float
        Biological age.
    light_ramp : array_like
        Relative light intensities.

    Returns
    -------
    dict with light_intensity, radical_concentration.
    """
    params = age_to_params(age)
    radicals = np.array([radical_steady_state(params, 1.0, l)
                         for l in light_ramp])

    return {
        'light_intensity': light_ramp,
        'radical_concentration': radicals,
        'age': age,
        'params': params
    }


# ─── Condition labels for ML ──────────────────────────────────────────
CONDITION_MAP = {
    0: 'Young healthy (20-35)',
    1: 'Middle-age (40-55)',
    2: 'Aged healthy (60-80)',
    3: 'Disease state (neurodegenerative/metabolic)'
}


def condition_label(age, disease_state=False):
    """
    Return a numerical condition label for a given age/state.

    Labels:
      0: Young (20-35)
      1: Middle (40-55)
      2: Aged (60-80)
      3: Disease (any age, disease flag)

    Parameters
    ----------
    age : float
        Biological age.
    disease_state : bool
        Whether disease marker is present.

    Returns
    -------
    label : int (0-3)
    """
    if disease_state:
        return 3
    if age < 35:
        return 0
    if age < 55:
        return 1
    return 2
