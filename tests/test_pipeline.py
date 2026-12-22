"""
Unit tests on synthetic data. No project data is read.

Run with:  make test
"""

import logging
import unittest

import numpy as np
import pandas as pd
import torch

from src.analysis import prediction
from src.analysis.clustering import _k_candidates, knee_point
from src.analysis.evaluation import compute_cluster_metrics, compute_prediction_metrics
from src.config import clean_section_code, extract_borough, section_to_district
from src.processing.aggregate import build_weekly_agg, fill_missing_weeks

logging.disable(logging.CRITICAL)


def synthetic_weekly(n_districts: int = 3, n_weeks: int = 170, seed: int = 0) -> pd.DataFrame:
    """Seasonal weekly series for a few made-up districts."""
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2010-01-04", periods=n_weeks, freq="W-MON")
    t = np.arange(n_weeks)
    frames = []
    for d in range(n_districts):
        season = 20 * np.sin(2 * np.pi * t / 52 + d)
        refuse = 100 + 30 * d + season + rng.normal(0, 3, n_weeks)
        frames.append(pd.DataFrame({
            "District_Code": f"ZZ{d:02d}",
            "week_start": weeks,
            "tons_refuse": refuse,
            "tons_paper": 0.1 * refuse + rng.normal(0, 1, n_weeks),
            "tons_mgp": 0.05 * refuse + rng.normal(0, 1, n_weeks),
        }))
    return pd.concat(frames, ignore_index=True)


class TestCodes(unittest.TestCase):
    def test_section_normalization(self):
        self.assertEqual(clean_section_code(" BKW061 "), "BKS061")
        self.assertEqual(clean_section_code("BKE091"), "BKN091")
        self.assertEqual(clean_section_code("BKE131"), "BKS131")
        self.assertEqual(clean_section_code("BXW031"), "BX031")
        self.assertEqual(clean_section_code("QS071"), "QE071")
        self.assertEqual(clean_section_code("MW011"), "MN011")
        self.assertEqual(clean_section_code("SI011"), "SI011")

    def test_district_is_consistent_with_section(self):
        for raw, district in [
            ("BKE091", "BKN09"), ("BKW061", "BKS06"), ("BXW031", "BX03"),
            ("MW011", "MN01"), ("QW091", "QW09"), ("SI011", "SI01"),
        ]:
            section = clean_section_code(raw)
            self.assertEqual(section_to_district(section), district)
            self.assertTrue(section.startswith(district))
            self.assertNotEqual(extract_borough(district), "Unknown")


class TestAggregation(unittest.TestCase):
    def test_missing_weeks_are_filled_within_span_only(self):
        weekly = pd.DataFrame({
            "g": ["a", "a", "b", "b"],
            "week_start": pd.to_datetime(["2010-01-04", "2010-01-25", "2010-01-11", "2010-01-18"]),
            "tons_refuse": [1.0, 2.0, 3.0, 4.0],
        })
        out = fill_missing_weeks(weekly, "g", ["tons_refuse"])
        a = out[out["g"] == "a"]
        self.assertEqual(len(a), 4)                       # 2 gap weeks added
        self.assertEqual(a["tons_refuse"].tolist(), [1.0, 0.0, 0.0, 2.0])
        self.assertEqual(len(out[out["g"] == "b"]), 2)    # not padded to a's span

    def test_weekly_aggregation(self):
        loads = pd.DataFrame({
            "District_Code": ["ZZ01"] * 4,
            "Collection_Date": pd.to_datetime(
                ["2010-01-04", "2010-01-06", "2010-01-06", "2010-01-20"]
            ),
            "Material_Type_Code": [1, 1, 31, 33],
            "Tons_Collected": [5.0, 7.0, 2.0, 1.0],
        })
        out = build_weekly_agg(loads, "District_Code")
        self.assertEqual(out["week_start"].tolist(), list(pd.date_range("2010-01-04", periods=3, freq="W-MON")))
        self.assertEqual(out["tons_refuse"].tolist(), [12.0, 0.0, 0.0])
        self.assertEqual(out["tons_total"].tolist(), [14.0, 0.0, 1.0])


class TestPopulationInterpolation(unittest.TestCase):
    def test_population_is_conserved_when_tracts_extend_past_sections(self):
        import geopandas as gpd
        from shapely.geometry import box

        from src.processing.spatial import spatial_join_population

        crs = "EPSG:2263"
        sections = gpd.GeoDataFrame(
            {"Section_Code": ["ZZ011", "ZZ012"]},
            geometry=[box(0, 0, 1000, 1000), box(1000, 0, 2000, 1000)],
            crs=crs,
        )
        tracts = gpd.GeoDataFrame(
            {"GEOID": ["t1", "t2", "t3"], "population": [100.0, 300.0, 50.0]},
            geometry=[
                box(0, -1000, 1000, 1000),     # half "over water" below section 1
                box(500, 0, 1500, 1000),       # straddles both sections equally
                box(5000, 5000, 6000, 6000),   # outside every section
            ],
            crs=crs,
        )
        out = spatial_join_population(sections, tracts).set_index("Section_Code")["population"]
        self.assertEqual(out["ZZ011"], 250)    # all of t1 + half of t2
        self.assertEqual(out["ZZ012"], 150)    # half of t2
        self.assertEqual(out.sum(), 400)       # t3 has no overlap and is reported, not spread


class TestMetrics(unittest.TestCase):
    def test_prediction_metrics(self):
        m = compute_prediction_metrics(np.array([10.0, 20.0, 0.0]), np.array([12.0, 18.0, 1.0]))
        self.assertAlmostEqual(m["mae"], 5 / 3)
        self.assertAlmostEqual(m["mape"], 0.15)           # the zero is excluded
        perfect = compute_prediction_metrics(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
        self.assertAlmostEqual(perfect["r2"], 1.0)

    def test_cluster_metrics_ignore_noise_and_degenerate_cases(self):
        X = np.vstack([np.zeros((5, 2)), np.ones((5, 2)) * 10, [[100.0, 100.0]]])
        labels = np.array([0] * 5 + [1] * 5 + [-1])
        m = compute_cluster_metrics(X, labels)
        self.assertEqual(m["n_clusters"], 2)
        self.assertGreater(m["silhouette"], 0.9)
        self.assertTrue(np.isnan(compute_cluster_metrics(X, np.zeros(11, dtype=int))["silhouette"]))

    def test_k_candidates_and_knee(self):
        self.assertEqual(_k_candidates(5, range(2, 16)), [2, 3, 4])
        curve = np.array([1.0, 1.1, 1.2, 1.3, 1.4, 5.0, 9.0])
        self.assertEqual(knee_point(curve), 4)


class TestForecastProtocol(unittest.TestCase):
    """The autoregressive models must not see observed test-period values."""

    @classmethod
    def setUpClass(cls):
        df = synthetic_weekly()
        cls.train, cls.test = prediction.temporal_split(df)
        cls.test_shifted = cls.test.copy()
        for col in ["tons_refuse", "tons_paper", "tons_mgp"]:
            cls.test_shifted[col] = cls.test_shifted[col] * 10 + 1000

    def _assert_no_leak(self, a: pd.DataFrame, b: pd.DataFrame):
        key = ["model", "District_Code", "week_start"]
        a, b = a.sort_values(key), b.sort_values(key)
        self.assertEqual(len(a), len(self.test) * a["model"].nunique())
        np.testing.assert_allclose(a["y_pred"].to_numpy(), b["y_pred"].to_numpy(), rtol=1e-6)
        self.assertFalse(np.allclose(a["y_true"].to_numpy(), b["y_true"].to_numpy()))

    def test_gradient_boosting_ignores_test_actuals(self):
        a = prediction.run_gradient_boosting(self.train, self.test, "District_Code", save=False)
        b = prediction.run_gradient_boosting(self.train, self.test_shifted, "District_Code", save=False)
        self._assert_no_leak(a, b)
        # and the forecast is useful on an easy seasonal series
        m = compute_prediction_metrics(a["y_true"].to_numpy(), a["y_pred"].to_numpy())
        self.assertLess(m["mape"], 0.15)

    def test_lstm_ignores_test_actuals(self):
        kw = dict(n_epochs=2, save=False, device=torch.device("cpu"))
        a = prediction.run_lstm(self.train, self.test, "District_Code", **kw)
        b = prediction.run_lstm(self.train, self.test_shifted, "District_Code", **kw)
        self._assert_no_leak(a, b)

    def test_training_and_forecast_features_agree(self):
        X, y, histories, idx = prediction._gb_training_set(self.train, "District_Code")
        self.assertEqual(X.shape[1], len(prediction.GB_FEATURES))
        d = sorted(histories)[0]
        h = histories[d]
        n_rows = len(h) - prediction.GB_MIN_HISTORY
        # last training row for the first district: lag_1 is the previous week's value
        self.assertEqual(X["lag_1"].iloc[n_rows - 1], h[-2])
        self.assertEqual(y[n_rows - 1], h[-1])


if __name__ == "__main__":
    unittest.main()
