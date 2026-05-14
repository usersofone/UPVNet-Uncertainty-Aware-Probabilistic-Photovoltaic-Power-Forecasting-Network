
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.stats import pearsonr, norm
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

METRIC_UNITS = {
    "MAE": "(standardized)",
    "MSE": "(standardized^2)",
    "RMSE": "(standardized)",
    "MAPE": "%",
    "R2": "(dimensionless)",
    "Corr": "(dimensionless)",
    "nMAE": "%",
    "nRMSE": "%",
    "CRPS": "(standardized)",
    "PICP": "%",
    "MPIW": "(standardized)",
    "WS": "(standardized)",
    "SS": "%"
}

def compute_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    pred_var: Optional[np.ndarray] = None,
    ref_nrmse: Optional[float] = None
) -> Dict[str, Optional[float]]:


    preds = preds.flatten()
    targets = targets.flatten()

    if pred_var is not None:
        pred_var = pred_var.flatten()

    if len(preds) == 0 or len(targets) == 0:
        return {k: 0.0 for k in METRIC_UNITS.keys()}


    mse = float(mean_squared_error(targets, preds))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(targets, preds))
    r2 = float(r2_score(targets, preds)) if len(targets) > 1 else 0.0


    non_zero_mask = np.abs(targets) > 1e-8
    if np.any(non_zero_mask):
        mape = float(np.mean(np.abs((targets[non_zero_mask] - preds[non_zero_mask]) / targets[non_zero_mask])) * 100)
    else:
        mape = 0.0


    if len(targets) > 1 and np.std(preds) > 1e-8 and np.std(targets) > 1e-8:
        corr, _ = pearsonr(targets, preds)
        corr = float(corr) if not np.isnan(corr) else 0.0
    else:
        corr = 0.0



    target_mean = np.mean(targets)
    if abs(target_mean) > 1e-8:
        nmae = (mae / target_mean) * 100
        nrmse = (rmse / target_mean) * 100
    else:
        nmae = 0.0
        nrmse = 0.0



    if ref_nrmse is not None and ref_nrmse > 1e-8:
        ss = (1 - nrmse / ref_nrmse) * 100
    else:
        ss = None

    metrics = {
        "MAE": round(mae, 6),
        "MSE": round(mse, 6),
        "RMSE": round(rmse, 6),
        "MAPE": round(mape, 4),
        "R2": round(r2, 6),
        "Corr": round(corr, 6),
        "nMAE": round(nmae, 4),
        "nRMSE": round(nrmse, 4),
        "SS": round(ss, 4) if ss is not None else None
    }


    if pred_var is not None:

        std = np.sqrt(np.clip(pred_var, 1e-9, None))



        z = (targets - preds) / std
        pdf = norm.pdf(z)
        cdf = norm.cdf(z)
        crps_val = std * (z * (2 * cdf - 1) + 2 * pdf - 1 / np.sqrt(np.pi))
        crps = float(np.mean(crps_val))


        alpha = 0.05
        z_score = 1.96


        lower = preds - z_score * std
        upper = preds + z_score * std



        inside = (targets >= lower) & (targets <= upper)
        picp = float(np.mean(inside)) * 100



        width = upper - lower
        mpiw = float(np.mean(width))







        ws_scores = width.copy()

        mask_below = targets < lower
        mask_above = targets > upper


        penalty_factor = 2.0 / alpha

        ws_scores[mask_below] += penalty_factor * (lower[mask_below] - targets[mask_below])
        ws_scores[mask_above] += penalty_factor * (targets[mask_above] - upper[mask_above])

        ws = float(np.mean(ws_scores))


        metrics.update({
            "CRPS": round(crps, 6),
            "PICP": round(picp, 4),
            "MPIW": round(mpiw, 6),
            "WS": round(ws, 6)
        })
    else:

        metrics.update({
            "CRPS": None, "PICP": None, "MPIW": None, "WS": None
        })

    return metrics

def format_metrics(metrics: Dict[str, Optional[float]], prefix: str = "") -> str:
    parts = []

    order = ["MAE", "RMSE", "R2", "nRMSE", "CRPS", "PICP", "WS"]


    for k in order:
        if k in metrics and metrics[k] is not None:
            parts.append(f"{k}={metrics[k]:.4f}")


    for k, v in metrics.items():
        if k not in order and v is not None:
             parts.append(f"{k}={v:.4f}")

    return f"{prefix}{' | '.join(parts)}"

def verify_metrics(preds: np.ndarray, targets: np.ndarray, verbose: bool = True) -> Dict[str, float]:


    return compute_metrics(preds, targets, pred_var=None)
