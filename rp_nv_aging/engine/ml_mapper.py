"""
ML Disease Condition Mapper
============================

Simple ML model that maps NV T1 measurements (simulated) to
biological aging/disease conditions.

Feature space (from NV measurement):
  - T₁_rel: T1 value normalized to baseline
  - T₁_rate: T1 change rate under light challenge
  - C_rel: ODMR contrast relative to baseline
  - B_sensitivity: Magnetic field dependence of T1
  - response_time: Time constant of light response

Target:
  - Condition: Young (0), Middle (1), Aged (2), Disease (3)

Reference:
  - Structured as a simplified version of P3 ML predictor
  - Uses scikit-learn compatible API
  - Designed to demonstrate "NV → Aging biomarker" concept
"""

import numpy as np

# Try sklearn, fall back to numpy-only implementation
try:
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, r2_score, classification_report
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


def generate_training_data(n_samples=200, noise_level=0.05, rng_seed=42):
    """
    Generate synthetic training data for the NV→Aging classifier.

    Features (4 per sample):
      [0] T1_rel: T1 normalized to young baseline (1.0 = young)
      [1] T1_rate: T1 change rate under light challenge
      [2] C_rel: ODMR contrast normalized to young baseline
      [3] B_sens: Magnetic field sensitivity (mT⁻¹)

    Target:
      condition: 0=Young, 1=Middle, 2=Aged, 3=Disease

    Parameters
    ----------
    n_samples : int
        Number of samples to generate.
    noise_level : float
        Fractional noise to add.
    rng_seed : int
        Random seed.

    Returns
    -------
    X : ndarray (n_samples, 4)
        Feature matrix.
    y : ndarray (n_samples,)
        Labels.
    condition_names : list
        Condition names.
    """
    rng = np.random.RandomState(rng_seed)
    n_per_class = n_samples // 4
    X_list, y_list = [], []

    # Condition-specific feature means
    # [T1_rel, T1_rate, C_rel, B_sens]
    means = {
        0: np.array([1.0, 0.0, 1.0, 1.0]),
        1: np.array([0.7, -0.3, 0.85, 0.8]),
        2: np.array([0.4, -0.6, 0.65, 0.6]),
        3: np.array([0.2, -0.85, 0.40, 0.3]),
    }

    for cond, mean in means.items():
        n = n_per_class
        X_c = mean + noise_level * rng.randn(n, 4)
        # Ensure physical constraints
        X_c[:, 0] = np.clip(X_c[:, 0], 0.05, 1.5)  # T1_rel
        X_c[:, 1] = np.clip(X_c[:, 1], -1.0, 0.5)   # T1_rate
        X_c[:, 2] = np.clip(X_c[:, 2], 0.1, 1.2)    # C_rel
        X_c[:, 3] = np.clip(X_c[:, 3], 0.1, 1.5)    # B_sens
        X_list.append(X_c)
        y_list.append(np.full(n, cond))

    X = np.vstack(X_list)
    y = np.concatenate(y_list)

    # Shuffle
    idx = rng.permutation(len(y))
    X, y = X[idx], y[idx]

    condition_names = [
        'Young (20-35)',
        'Middle (40-55)',
        'Aged (60-80)',
        'Disease'
    ]

    return X, y, condition_names


def train_classifier(X, y):
    """
    Train a classifier to map NV features → condition.

    Parameters
    ----------
    X : ndarray (n_samples, n_features)
    y : ndarray (n_samples,)

    Returns
    -------
    model : classifier object
        Trained classifier (or None if sklearn unavailable).
    report : dict
        Training results.
    """
    if not SKLEARN_AVAILABLE:
        # Fallback: simple nearest-centroid classifier
        return _nearest_centroid_classifier(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100, max_depth=5, random_state=42,
        class_weight='balanced'
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_pred_train = model.predict(X_train)
    accuracy = accuracy_score(y_test, y_pred)
    train_acc = accuracy_score(y_train, y_pred_train)

    # Feature importance
    importances = model.feature_importances_

    report = {
        'accuracy': accuracy,
        'train_accuracy': train_acc,
        'n_features': X.shape[1],
        'n_classes': len(np.unique(y)),
        'n_samples': len(y),
        'feature_names': ['T1_rel', 'T1_rate', 'C_rel', 'B_sens'],
        'feature_importances': importances,
        'class_report': classification_report(y_test, y_pred,
                                               output_dict=True,
                                               zero_division=0),
    }

    return model, report


def _nearest_centroid_classifier(X, y):
    """
    Fallback nearest-centroid classifier (no sklearn dependency).
    """
    classes = np.unique(y)
    centroids = {}
    for c in classes:
        centroids[c] = X[y == c].mean(axis=0)

    def predict(X_new):
        dists = np.zeros((X_new.shape[0], len(classes)))
        for c in classes:
            dists[:, int(c)] = np.linalg.norm(X_new - centroids[c], axis=1)
        return classes[np.argmin(dists, axis=1)]

    model = type('NearestCentroid', (), {
        'predict': predict,
        'centroids_': centroids,
        'classes_': classes
    })()

    y_pred = predict(X)
    accuracy = np.mean(y_pred == y)

    report = {
        'accuracy': accuracy,
        'train_accuracy': accuracy,
        'n_features': X.shape[1],
        'n_classes': len(classes),
        'n_samples': len(y),
        'feature_names': ['T1_rel', 'T1_rate', 'C_rel', 'B_sens'],
        'feature_importances': np.ones(4) / 4,
        'method': 'nearest_centroid (sklearn unavailable)',
    }

    return model, report


def predict_condition(model, feature_vector):
    """
    Predict condition from NV measurement features.

    Parameters
    ----------
    model : classifier
        Trained classifier.
    feature_vector : array_like (4,)
        NV features [T1_rel, T1_rate, C_rel, B_sens].

    Returns
    -------
    label : int
        Predicted condition label.
    """
    X = np.asarray(feature_vector).reshape(1, -1)
    return model.predict(X)[0]


def t1_to_features(T1, T1_young=2e-3, T1_rate=0.0, C_rel=1.0, B_sens=1.0):
    """
    Convert raw NV measurements to ML feature vector.

    Parameters
    ----------
    T1 : float
        Measured T1 [s].
    T1_young : float
        Young baseline T1 [s].
    T1_rate : float
        T1 change rate under challenge.
    C_rel : float
        ODMR contrast relative to young baseline.
    B_sens : float
        Magnetic field sensitivity [mT⁻¹].

    Returns
    -------
    features : ndarray (4,)
    """
    return np.array([
        max(0.01, T1 / T1_young),  # T1_rel
        T1_rate,                    # T1_rate
        C_rel,                      # C_rel
        B_sens                      # B_sens
    ])
