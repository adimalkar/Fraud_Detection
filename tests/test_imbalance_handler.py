import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from imbalance_handler import ImbalancedFraudSampler


def _assert_threshold_consistency(y_true, y_prob, cost_fp, cost_fn, result):
    """Verify returned metrics and loss match (y_prob >= optimal_threshold)."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob_arr >= result["optimal_threshold"]).astype(np.int64)

    tp = int(np.sum((y_true_arr == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true_arr == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true_arr == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true_arr == 0) & (y_pred == 0)))

    metrics = result["metrics_at_optimal_threshold"]
    assert (metrics["tp"], metrics["fp"], metrics["fn"], metrics["tn"]) == (tp, fp, fn, tn)
    assert result["estimated_loss_usd"] == pytest.approx(fp * cost_fp + fn * cost_fn)


class TestInitValidation:
    @pytest.mark.parametrize("bad_ratio", [0.0, 1.0, -0.2, 1.5, np.nan, np.inf, -np.inf, True, False, "0.1"])
    def test_invalid_target_fraud_ratio_raises(self, bad_ratio):
        with pytest.raises(ValueError):
            ImbalancedFraudSampler(target_fraud_ratio=bad_ratio)

    def test_valid_target_fraud_ratio(self):
        sampler = ImbalancedFraudSampler(target_fraud_ratio=0.05)
        assert sampler.target_fraud_ratio == pytest.approx(0.05)


class TestCostSensitiveThresholdTuning:
    def test_separable_predictions(self):
        sampler = ImbalancedFraudSampler()
        y_true = np.array([0, 0, 0, 1, 1])
        y_prob = np.array([0.05, 0.1, 0.2, 0.8, 0.95])

        res = sampler.cost_sensitive_threshold_tuning(y_true, y_prob, cost_fp=10.0, cost_fn=500.0)
        assert res["optimal_threshold"] == pytest.approx(0.5)
        assert res["estimated_loss_usd"] == pytest.approx(0.0)
        assert res["auprc"] == pytest.approx(1.0)
        assert res["metrics_at_optimal_threshold"] == {
            "tp": 2,
            "fp": 0,
            "fn": 0,
            "tn": 3,
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
        }
        _assert_threshold_consistency(y_true, y_prob, 10.0, 500.0, res)

    def test_sub_0_01_optimal_threshold_found(self):
        # Coarse linspace(0.01, 0.99, 100) misses optimal thresholds below 0.01.
        sampler = ImbalancedFraudSampler()
        y_true = np.array([0, 0, 0, 1, 1])
        y_prob = np.array([0.0005, 0.001, 0.002, 0.004, 0.008])

        res = sampler.cost_sensitive_threshold_tuning(y_true, y_prob, cost_fp=10.0, cost_fn=500.0)
        assert 0.002 < res["optimal_threshold"] <= 0.004
        assert res["estimated_loss_usd"] == pytest.approx(0.0)
        assert res["metrics_at_optimal_threshold"]["tp"] == 2
        assert res["metrics_at_optimal_threshold"]["fp"] == 0
        _assert_threshold_consistency(y_true, y_prob, 10.0, 500.0, res)

    def test_above_0_99_optimal_threshold_found(self):
        sampler = ImbalancedFraudSampler()
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.991, 0.994, 0.996, 0.999])

        res = sampler.cost_sensitive_threshold_tuning(y_true, y_prob, cost_fp=1000.0, cost_fn=1.0)
        assert 0.994 < res["optimal_threshold"] <= 0.996
        assert res["estimated_loss_usd"] == pytest.approx(0.0)
        _assert_threshold_consistency(y_true, y_prob, 1000.0, 1.0, res)

    def test_extreme_imbalance_exact_vs_brute_force(self):
        rng = np.random.default_rng(7)
        y_true = np.array([0] * 995 + [1] * 5)
        y_prob = np.concatenate([rng.uniform(0.0, 0.03, 995), rng.uniform(0.005, 0.15, 5)])

        sampler = ImbalancedFraudSampler()
        res = sampler.cost_sensitive_threshold_tuning(y_true, y_prob, cost_fp=10.0, cost_fn=500.0)

        # Verify against brute-force evaluation over every unique probability + endpoints.
        candidates = np.unique(np.concatenate(([0.0, 1.0], y_prob)))
        brute_min = min(
            np.sum((y_true == 0) & (y_prob >= t)) * 10.0 + np.sum((y_true == 1) & (y_prob < t)) * 500.0
            for t in candidates
        )
        assert res["estimated_loss_usd"] == pytest.approx(brute_min)
        _assert_threshold_consistency(y_true, y_prob, 10.0, 500.0, res)

    def test_nearly_identical_probabilities_preserve_separation(self):
        sampler = ImbalancedFraudSampler()
        p_low = 0.1
        p_high = float(np.nextafter(0.1, 1.0))
        y_true = np.array([0, 1])
        y_prob = np.array([p_low, p_high])

        res = sampler.cost_sensitive_threshold_tuning(y_true, y_prob, cost_fp=10.0, cost_fn=500.0)
        assert res["estimated_loss_usd"] == pytest.approx(0.0)
        _assert_threshold_consistency(y_true, y_prob, 10.0, 500.0, res)

    def test_all_positive_cutoff_when_fp_is_zero_cost(self):
        sampler = ImbalancedFraudSampler()
        y_true = np.array([1, 1, 1])
        y_prob = np.array([0.05, 0.2, 0.8])

        res = sampler.cost_sensitive_threshold_tuning(y_true, y_prob, cost_fp=0.0, cost_fn=500.0)
        assert res["optimal_threshold"] == pytest.approx(0.0)
        assert res["estimated_loss_usd"] == pytest.approx(0.0)
        _assert_threshold_consistency(y_true, y_prob, 0.0, 500.0, res)

    def test_all_negative_cutoff_when_max_prob_is_one(self):
        sampler = ImbalancedFraudSampler()
        y_true = np.array([0, 0])
        y_prob = np.array([0.2, 1.0])

        res = sampler.cost_sensitive_threshold_tuning(y_true, y_prob, cost_fp=50.0, cost_fn=10.0)
        assert res["estimated_loss_usd"] == pytest.approx(0.0)
        assert res["metrics_at_optimal_threshold"]["fp"] == 0
        assert res["optimal_threshold"] > 1.0
        _assert_threshold_consistency(y_true, y_prob, 50.0, 10.0, res)

    def test_tie_breaking_prefers_higher_f1_over_degenerate_cut(self):
        sampler = ImbalancedFraudSampler()
        y_true = np.array([0, 1])
        y_prob = np.array([0.2, 0.8])

        # With cost_fp == 0, both t=0.5 (tp=1,fp=0,f1=1) and t=0.0 (tp=1,fp=1,f1=0.67) have 0 loss.
        res_fp0 = sampler.cost_sensitive_threshold_tuning(y_true, y_prob, cost_fp=0.0, cost_fn=500.0)
        assert res_fp0["metrics_at_optimal_threshold"]["f1"] == pytest.approx(1.0)
        assert res_fp0["optimal_threshold"] == pytest.approx(0.5)

        # With cost_fn == 0, both t=0.5 (f1=1) and t=1.0 (tp=0,fn=1,f1=0) have 0 loss.
        res_fn0 = sampler.cost_sensitive_threshold_tuning(y_true, y_prob, cost_fp=10.0, cost_fn=0.0)
        assert res_fn0["metrics_at_optimal_threshold"]["f1"] == pytest.approx(1.0)
        assert res_fn0["optimal_threshold"] == pytest.approx(0.5)

    def test_float_noise_does_not_distort_tie_breaking(self):
        sampler = ImbalancedFraudSampler()
        # Cut 1 (t between 0.2 and 0.9): fp=0, fn=1 -> loss=0.3
        # Cut 3 (t between 0.1 and 0.2): fp=3, fn=0 -> loss=3*0.1 = 0.30000000000000004
        # Cut 3 has higher F1 (2*2/(4+3+0)=4/7 vs 2*1/(2+0+1)=2/3 -> wait: 2/3 > 4/7; make cut 3 higher F1!)
        # With y_true = [0, 0, 1, 1, 1] and probs [0.1, 0.2, 0.2, 0.2, 0.9]:
        # Cut 1 (k=1): tp=1, fp=0, fn=2 -> loss = 2 * 0.15 = 0.3, f1 = 2/4 = 0.5
        # Cut 4 (k=4): tp=3, fp=1, fn=0 -> loss = 1 * 0.3 = 0.3 (or 3 * 0.1 = 0.30000000000000004), f1 = 6/7 = 0.857
        y_true = np.array([0, 0, 1, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.2, 0.2, 0.9])
        res = sampler.cost_sensitive_threshold_tuning(y_true, y_prob, cost_fp=0.3, cost_fn=0.15)
        assert res["metrics_at_optimal_threshold"]["tp"] == 3
        assert res["metrics_at_optimal_threshold"]["fp"] == 1
        _assert_threshold_consistency(y_true, y_prob, 0.3, 0.15, res)

    def test_small_positive_cost_not_treated_as_zero(self):
        sampler = ImbalancedFraudSampler()
        y_true = np.array([0, 1])
        y_prob = np.array([0.2, 0.8])
        res = sampler.cost_sensitive_threshold_tuning(y_true, y_prob, cost_fp=1e-15, cost_fn=1e-15)
        assert res["estimated_loss_usd"] == pytest.approx(0.0)
        assert res["metrics_at_optimal_threshold"]["fp"] == 0
        assert res["metrics_at_optimal_threshold"]["fn"] == 0


class TestClassAndLabelEdgeCases:
    def test_zero_positive_split_no_warning_and_zero_auprc(self):
        sampler = ImbalancedFraudSampler()
        y_true = np.array([0, 0, 0, 0])
        y_prob = np.array([0.1, 0.2, 0.3, 0.4])

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = sampler.cost_sensitive_threshold_tuning(y_true, y_prob)

        assert caught == []
        assert res["auprc"] == 0.0
        assert res["estimated_loss_usd"] == 0.0
        assert res["optimal_threshold"] == pytest.approx(1.0)
        assert res["metrics_at_optimal_threshold"] == {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 4,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }

    def test_all_positive_split(self):
        sampler = ImbalancedFraudSampler()
        y_true = np.array([1, 1, 1, 1])
        y_prob = np.array([0.05, 0.2, 0.7, 0.9])

        res = sampler.cost_sensitive_threshold_tuning(y_true, y_prob)
        assert res["auprc"] == pytest.approx(1.0)
        assert res["estimated_loss_usd"] == pytest.approx(0.0)
        assert res["optimal_threshold"] == pytest.approx(0.0)
        assert res["metrics_at_optimal_threshold"] == {
            "tp": 4,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
        }

    def test_constant_predictions_auprc_equals_prevalence(self):
        sampler = ImbalancedFraudSampler()
        y_true = np.array([0] * 99 + [1])
        y_prob = np.full(100, 0.01)

        res = sampler.cost_sensitive_threshold_tuning(y_true, y_prob, cost_fp=10.0, cost_fn=500.0)
        # Constant uninformative predictor must have AUPRC = prevalence (0.01), not 0.505.
        assert res["auprc"] == pytest.approx(0.01)
        _assert_threshold_consistency(y_true, y_prob, 10.0, 500.0, res)

    def test_single_sample_inputs(self):
        sampler = ImbalancedFraudSampler()
        res_neg = sampler.cost_sensitive_threshold_tuning([0], [0.4])
        assert res_neg["auprc"] == 0.0
        assert res_neg["estimated_loss_usd"] == 0.0
        _assert_threshold_consistency([0], [0.4], 10.0, 500.0, res_neg)

        res_pos = sampler.cost_sensitive_threshold_tuning([1], [0.4])
        assert res_pos["auprc"] == 1.0
        assert res_pos["estimated_loss_usd"] == 0.0
        _assert_threshold_consistency([1], [0.4], 10.0, 500.0, res_pos)

    def test_bool_and_float_and_series_labels_match_int(self):
        sampler = ImbalancedFraudSampler()
        y_int = np.array([0, 1, 0, 1], dtype=np.int64)
        y_bool = np.array([False, True, False, True], dtype=bool)
        y_float = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
        y_series = pd.Series([0, 1, 0, 1])
        p_series = pd.Series([0.1, 0.9, 0.2, 0.8])

        res_int = sampler.cost_sensitive_threshold_tuning(y_int, p_series)
        res_bool = sampler.cost_sensitive_threshold_tuning(y_bool, [0.1, 0.9, 0.2, 0.8])
        res_float = sampler.cost_sensitive_threshold_tuning(y_float, p_series)
        res_series = sampler.cost_sensitive_threshold_tuning(y_series, p_series)

        assert res_bool == res_int
        assert res_float == res_int
        assert res_series == res_int

    def test_does_not_mutate_input_arrays(self):
        sampler = ImbalancedFraudSampler()
        y_true = np.array([0, 1, 0, 1])
        y_prob = np.array([0.2, 0.9, 0.1, 0.8])
        y_true_copy = y_true.copy()
        y_prob_copy = y_prob.copy()

        sampler.cost_sensitive_threshold_tuning(y_true, y_prob)
        np.testing.assert_array_equal(y_true, y_true_copy)
        np.testing.assert_array_equal(y_prob, y_prob_copy)


class TestInputValidation:
    def test_empty_inputs_raise(self):
        sampler = ImbalancedFraudSampler()
        with pytest.raises(ValueError):
            sampler.cost_sensitive_threshold_tuning([], [])

    def test_length_mismatch_raises(self):
        sampler = ImbalancedFraudSampler()
        with pytest.raises(ValueError):
            sampler.cost_sensitive_threshold_tuning([0, 1], [0.1, 0.2, 0.3])

    @pytest.mark.parametrize(
        "bad_y,bad_p",
        [
            (np.array([[0, 1]]), np.array([[0.1, 0.9]])),
            (np.array(1), np.array(0.5)),
            ([0, 1], np.array([[0.1], [0.9]])),
        ],
    )
    def test_non_1d_inputs_raise(self, bad_y, bad_p):
        sampler = ImbalancedFraudSampler()
        with pytest.raises(ValueError):
            sampler.cost_sensitive_threshold_tuning(bad_y, bad_p)

    @pytest.mark.parametrize(
        "bad_y_true",
        [
            [-1, 1],
            [0, 1, 2],
            [0.0, 0.5],
            [0.0, np.nan],
            [0.0, np.inf],
            ["0", "1"],
            pd.Series([0, pd.NA], dtype="Int64"),
            pd.Series([False, pd.NA], dtype="boolean"),
        ],
    )
    def test_invalid_y_true_raises(self, bad_y_true):
        sampler = ImbalancedFraudSampler()
        with pytest.raises(ValueError):
            sampler.cost_sensitive_threshold_tuning(bad_y_true, [0.2] * len(bad_y_true))

    @pytest.mark.parametrize(
        "bad_y_prob",
        [
            [0.2, np.nan],
            [0.2, np.inf],
            [0.2, -np.inf],
            [-0.01, 0.5],
            [0.5, 1.01],
            [False, True],
            ["0.1", "0.9"],
        ],
    )
    def test_invalid_y_prob_raises(self, bad_y_prob):
        sampler = ImbalancedFraudSampler()
        with pytest.raises(ValueError):
            sampler.cost_sensitive_threshold_tuning([0, 1], bad_y_prob)

    @pytest.mark.parametrize("bad_cost", [-1.0, -1e-9, np.nan, np.inf, -np.inf, True, False, "10"])
    def test_invalid_costs_raise(self, bad_cost):
        sampler = ImbalancedFraudSampler()
        with pytest.raises(ValueError):
            sampler.cost_sensitive_threshold_tuning([0, 1], [0.1, 0.9], cost_fp=bad_cost, cost_fn=500.0)
        with pytest.raises(ValueError):
            sampler.cost_sensitive_threshold_tuning([0, 1], [0.1, 0.9], cost_fp=10.0, cost_fn=bad_cost)
