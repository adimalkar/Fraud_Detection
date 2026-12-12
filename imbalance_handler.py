import math
from typing import Any, Dict

import numpy as np
from sklearn.metrics import average_precision_score


def _parse_finite_float(value: Any, name: str) -> float:
    """Validate that `value` is a finite real number (excluding booleans)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite real number.")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be a finite real number.")
    return parsed


def _validate_non_negative_float(value: Any, name: str) -> float:
    """Validate that a cost parameter is a finite, non-negative real number."""
    parsed = _parse_finite_float(value, name)
    if parsed < 0.0:
        raise ValueError(f"{name} must be a finite, non-negative real number.")
    return parsed


def _validate_binary_labels(y_true: Any) -> np.ndarray:
    """Validate and normalize 1D binary ground-truth labels to int64 {0, 1}."""
    arr = np.asarray(y_true)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("y_true must be a non-empty 1D array-like.")

    if arr.dtype == np.bool_:
        return arr.astype(np.int64)
    if arr.dtype.kind in ("i", "u"):
        if not np.all((arr == 0) | (arr == 1)):
            raise ValueError("y_true must contain only binary labels {0, 1}.")
        return arr.astype(np.int64, copy=False)
    if arr.dtype.kind == "f":
        if not np.all(np.isfinite(arr)) or not np.all((arr == 0.0) | (arr == 1.0)):
            raise ValueError("y_true must contain only binary labels {0, 1}.")
        return arr.astype(np.int64)
    raise ValueError("y_true must contain only binary labels {0, 1}.")


def _validate_probabilities(y_prob: Any, expected_len: int) -> np.ndarray:
    """Validate and normalize 1D predicted probabilities in [0.0, 1.0]."""
    arr = np.asarray(y_prob)
    if arr.ndim != 1 or arr.size != expected_len:
        raise ValueError("y_prob must be a 1D array-like matching the length of y_true.")
    if arr.dtype == np.bool_ or arr.dtype.kind not in ("i", "u", "f"):
        raise ValueError("y_prob must contain numeric probabilities in [0.0, 1.0].")

    probs = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(probs)):
        raise ValueError("y_prob must contain only finite probabilities (no NaN or Inf).")
    if not np.all((probs >= 0.0) & (probs <= 1.0)):
        raise ValueError("y_prob values must be within [0.0, 1.0].")
    return probs


def _threshold_for_cut(sorted_probs: np.ndarray, cut: int) -> float:
    """Return a threshold t such that (probs >= t) selects the top `cut` sorted samples."""
    n = sorted_probs.size
    if cut == 0:
        return 1.0 if sorted_probs[0] < 1.0 else float(np.nextafter(1.0, 2.0))
    if cut == n:
        return 0.0

    lo = float(sorted_probs[cut])
    hi = float(sorted_probs[cut - 1])
    mid = 0.5 * (lo + hi)
    return mid if lo < mid <= hi else hi


class ImbalancedFraudSampler:
    """
    Utility suite for tackling severe class imbalance in financial transaction streams.
    Implements cost-sensitive decision threshold optimization and PR-AUC calibration.
    """

    def __init__(self, target_fraud_ratio: float = 0.10):
        ratio = _parse_finite_float(target_fraud_ratio, "target_fraud_ratio")
        if not (0.0 < ratio < 1.0):
            raise ValueError("target_fraud_ratio must be a finite float in (0, 1).")
        self.target_fraud_ratio = ratio

    def cost_sensitive_threshold_tuning(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        cost_fp: float = 10.0,
        cost_fn: float = 500.0
    ) -> Dict[str, Any]:
        """
        Finds the decision threshold that minimizes total financial loss.
        
        Args:
            y_true (np.ndarray): Binary ground truth labels (0 = Legitimate, 1 = Fraud)
            y_prob (np.ndarray): Model output predicted probabilities for class 1
            cost_fp (float): Operational cost of investigating a false positive alert ($)
            cost_fn (float): Average financial loss from an undetected fraudulent transaction ($)

        Returns:
            Dict: Optimal threshold, minimal estimated loss, and metrics at optimal threshold
        """
        labels = _validate_binary_labels(y_true)
        probs = _validate_probabilities(y_prob, labels.size)
        fp_cost = _validate_non_negative_float(cost_fp, "cost_fp")
        fn_cost = _validate_non_negative_float(cost_fn, "cost_fn")

        # Evaluate every exact cut between distinct probability values.
        order = np.argsort(-probs, kind="mergesort")
        sorted_probs = probs[order]
        sorted_true = labels[order]

        n = labels.size
        tp_cum = np.concatenate(([0], np.cumsum(sorted_true, dtype=np.int64)))
        fp_cum = np.concatenate(([0], np.cumsum(1 - sorted_true, dtype=np.int64)))
        total_pos = int(tp_cum[-1])
        total_neg = int(fp_cum[-1])

        distinct_mask = np.empty(n + 1, dtype=bool)
        distinct_mask[0] = True
        distinct_mask[n] = True
        distinct_mask[1:n] = sorted_probs[:-1] > sorted_probs[1:]
        cuts = np.flatnonzero(distinct_mask)

        tp_arr = tp_cum[cuts]
        fp_arr = fp_cum[cuts]
        fn_arr = total_pos - tp_arr
        tn_arr = total_neg - fp_arr

        losses = fp_arr.astype(np.float64) * fp_cost + fn_arr.astype(np.float64) * fn_cost
        min_loss = float(np.min(losses))
        tol = 1e-14 * min_loss
        tied_indices = np.flatnonzero(losses <= min_loss + tol)

        best_key = None
        best_result = None
        for idx in tied_indices:
            cut = int(cuts[idx])
            tp = int(tp_arr[idx])
            fp = int(fp_arr[idx])
            fn = int(fn_arr[idx])
            tn = int(tn_arr[idx])

            denom_f1 = 2 * tp + fp + fn
            f1 = (2.0 * tp / denom_f1) if denom_f1 > 0 else 0.0
            accuracy = (tp + tn) / n
            threshold = _threshold_for_cut(sorted_probs, cut)
            loss = float(losses[idx])

            # Prefer higher F1, higher accuracy, then threshold closer to 0.5 on exact-loss ties.
            key = (-f1, -accuracy, abs(threshold - 0.5))
            if best_key is None or key < best_key:
                best_key = key
                best_result = (threshold, loss, tp, fp, fn, tn, f1)

        best_threshold, best_loss, tp, fp, fn, tn, f1 = best_result
        precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0

        # Step-function AUPRC avoids trapezoidal overestimation across tied scores and
        # handles zero-positive splits cleanly without undefined-metric warnings.
        auprc = 0.0 if total_pos == 0 else float(average_precision_score(labels, probs))

        return {
            "optimal_threshold": float(best_threshold),
            "estimated_loss_usd": float(best_loss),
            "auprc": float(auprc),
            "metrics_at_optimal_threshold": {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
            },
        }
