"""Random forest residual correction with Gaussian spatial-weight features."""

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor


def rfsw_predict(
    train_xy,
    observed,
    baseline_oof,
    prediction_xy,
    baseline_prediction,
    *,
    sigma,
    alpha=1.0,
    rf_params=None,
    batch_size=4096,
):
    """Fit the RFSW residual stage and return corrected predictions.

    Use projected X and Y coordinates in the same distance units as sigma.
    Coordinate arrays must have shape (n_locations, 2). The response arrays
    must be one-dimensional and ordered to match their coordinate arrays.

    baseline_oof contains cross-fitted predictions for the training locations
    from baseline models that did not see each location's response.
    baseline_prediction contains predictions from the baseline model refitted
    on the full training set and evaluated at prediction_xy.

    sigma is the positive Gaussian bandwidth. alpha scales the predicted
    residual, with 0 returning the baseline and 1 applying the full correction.
    Pass selected RandomForestRegressor settings through rf_params. Select
    sigma, alpha and forest settings using training data only when evaluating
    held-out locations. This function performs the final fit and prediction.
    """
    train_xy = np.asarray(train_xy, dtype=float)
    prediction_xy = np.asarray(prediction_xy, dtype=float)
    observed = np.asarray(observed, dtype=float)
    baseline_oof = np.asarray(baseline_oof, dtype=float)
    baseline_prediction = np.asarray(baseline_prediction, dtype=float)

    if train_xy.ndim != 2 or train_xy.shape[1] != 2 or len(train_xy) < 2:
        raise ValueError("train_xy must contain at least two projected X-Y pairs.")
    if prediction_xy.ndim != 2 or prediction_xy.shape[1] != 2:
        raise ValueError("prediction_xy must have shape (n_locations, 2).")
    if observed.shape != (len(train_xy),) or baseline_oof.shape != observed.shape:
        raise ValueError("observed and baseline_oof must match the training rows.")
    if baseline_prediction.shape != (len(prediction_xy),):
        raise ValueError("baseline_prediction must match the prediction rows.")
    if not all(
        np.isfinite(array).all()
        for array in (train_xy, prediction_xy, observed, baseline_oof, baseline_prediction)
    ):
        raise ValueError("Coordinates and response arrays must contain finite values.")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive.")
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must lie between 0 and 1.")
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")

    corrected = baseline_prediction.copy()
    if alpha == 0 or len(corrected) == 0:
        return corrected

    def weights(query_xy):
        distances = cdist(query_xy, train_xy).astype(np.float32)
        return np.exp(-0.5 * (distances / sigma) ** 2).astype(np.float32)

    train_weights = weights(train_xy)
    np.fill_diagonal(train_weights, 0.0)
    settings = {"n_estimators": 160, "max_features": "sqrt", "random_state": 42}
    if rf_params is not None:
        settings.update(rf_params)
    forest = RandomForestRegressor(**settings)
    forest.fit(train_weights, observed - baseline_oof)

    for start in range(0, len(corrected), batch_size):
        rows = slice(start, start + batch_size)
        corrected[rows] += alpha * forest.predict(weights(prediction_xy[rows]))
    return corrected
