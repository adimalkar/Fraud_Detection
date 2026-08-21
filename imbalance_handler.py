import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any
from sklearn.metrics import precision_recall_curve, auc, f1_score, confusion_matrix


class ImbalancedFraudSampler:
    """
    Utility suite for tackling severe class imbalance in financial transaction streams.
    Implements cost-sensitive decision threshold optimization and PR-AUC calibration.
    """

    def __init__(self, target_fraud_ratio: float = 0.10):
        self.target_fraud_ratio = target_fraud_ratio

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
        thresholds = np.linspace(0.01, 0.99, 100)
        best_threshold = 0.5
        min_loss = float('inf')
        best_metrics = {}

        for t in thresholds:
            y_pred = (y_prob >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            
            total_loss = (fp * cost_fp) + (fn * cost_fn)
            
            if total_loss < min_loss:
                min_loss = total_loss
                best_threshold = t
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                best_metrics = {
                    "tp": int(tp),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tn": int(tn),
                    "precision": round(float(precision), 4),
                    "recall": round(float(recall), 4),
                    "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                }

        # Calculate AUPRC (Area Under Precision-Recall Curve)
        precision_arr, recall_arr, _ = precision_recall_curve(y_true, y_prob)
        auprc = auc(recall_arr, precision_arr)

        return {
            "optimal_threshold": round(float(best_threshold), 4),
            "estimated_loss_usd": round(float(min_loss), 2),
            "auprc": round(float(auprc), 4),
            "metrics_at_optimal_threshold": best_metrics
        }
