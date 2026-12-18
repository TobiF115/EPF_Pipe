"""Pretrained LightGBM models of the D-3 / D-2 12:00 slots (pipeline/lightgbm_slots.py)."""
import json
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from pipeline import lightgbm_slots
from pipeline.delivery_index import make_delivery_index
from pipeline.lstm_custom_loss.slots import get_slot
from pipeline.operational import slot_runner
from pipeline.operational.config import load_operational_config

REPO = Path(__file__).resolve().parents[1]


class LightGBMSlotsTest(unittest.TestCase):
    def test_enabled_only_for_d3_d2_noon(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LIGHTGBM_D2_D3", None)
            self.assertTrue(lightgbm_slots.enabled_for("d2_1200"))
            self.assertTrue(lightgbm_slots.enabled_for("d3_1200"))
            self.assertFalse(lightgbm_slots.enabled_for("d1_1200"))
            self.assertFalse(lightgbm_slots.enabled_for("d1_0700"))
        with mock.patch.dict(os.environ, {"LIGHTGBM_D2_D3": "false"}):
            self.assertFalse(lightgbm_slots.enabled_for("d2_1200"))

    def test_committed_models_are_complete(self):
        for slot in lightgbm_slots.SLOTS:
            self.assertTrue(lightgbm_slots.model_ready(REPO, slot), slot)
            meta = json.loads((lightgbm_slots.model_dir(REPO, slot) / "model.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["slot"], slot)
            self.assertEqual(meta["horizon_days"], get_slot(slot).horizon_days)
            self.assertEqual(meta["train_days"], lightgbm_slots.TRAIN_DAYS)
            self.assertEqual(len(meta["features"]), 50)
            self.assertNotIn(lightgbm_slots.SEVEN_DAY_AVERAGE_COLUMN, meta["features"])
            self.assertTrue({"price_d1", "price_d2", "price_d7", "d_wind_c0", "is_holiday"} <= set(meta["features"]))

    def test_models_load_with_crlf_line_endings(self):
        model = lightgbm_slots.model_dir(REPO, "d2_1200") / "seed_0.txt"
        X = np.random.default_rng(0).normal(100.0, 50.0, (50, 50))
        with tempfile.TemporaryDirectory() as tmp:
            crlf = Path(tmp) / "seed_0.txt"
            crlf.write_bytes(model.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
            np.testing.assert_allclose(
                lightgbm_slots.load_booster(crlf).predict(X), lightgbm_slots.load_booster(model).predict(X)
            )

    def test_missing_model_keeps_the_lstm_forecast(self):
        config = load_operational_config(REPO)
        spec = get_slot("d2_1200")
        target = date(2026, 12, 20)
        index = make_delivery_index([target])
        lstm = pd.DataFrame({"y_pred": np.full(96, 100.0), "y_true": np.nan}, index=index)
        quantiles = pd.DataFrame({"q0.500": np.full(96, 100.0)}, index=index)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(lightgbm_slots, "MODEL_ROOT", Path(tmp)):
            point, quant, info = slot_runner._with_lightgbm(
                config, spec, target, "06", pd.DataFrame({"price_da": []}), Path(tmp), "stem", lstm, quantiles,
                quantiles=(0.1, 0.5, 0.9),
            )
            self.assertFalse(info["used"])
            self.assertIn("No LightGBM model", info["error"])
            self.assertIs(point, lstm)
            self.assertIs(quant, quantiles)
            self.assertFalse(any(Path(tmp).iterdir()))

    def test_weight_default_and_override(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LIGHTGBM_WEIGHT_D2_1200", None)
            self.assertEqual(lightgbm_slots.lightgbm_weight("d2_1200"), 0.7)
        with mock.patch.dict(os.environ, {"LIGHTGBM_WEIGHT_D3_1200": "1"}):
            self.assertEqual(lightgbm_slots.lightgbm_weight("d3_1200"), 1.0)
        with mock.patch.dict(os.environ, {"LIGHTGBM_WEIGHT_D3_1200": "1.5"}), self.assertRaises(ValueError):
            lightgbm_slots.lightgbm_weight("d3_1200")

    def test_submits_weighted_mean_of_lightgbm_and_lstm(self):
        config = load_operational_config(REPO)
        spec = get_slot("d2_1200")
        target = date(2026, 12, 20)
        index = make_delivery_index([target])
        lstm = pd.DataFrame({"y_pred": np.full(96, 100.0), "y_true": np.nan}, index=index)
        quantiles = pd.DataFrame({"q0.500": np.full(96, 100.0)}, index=index)
        lgb = pd.DataFrame({"y_pred": np.full(96, 200.0)}, index=index)
        info = {"train_window": ["2025-12-19", "2026-12-18"]}
        persistence = mock.Mock(return_value=(pd.DataFrame({"q0.500": np.full(96, 1.0)}, index=index), {}))
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {"LIGHTGBM_WEIGHT_D2_1200": "0.7"}), \
                mock.patch.object(lightgbm_slots, "forecast", return_value=(lgb, info)), \
                mock.patch.object(slot_runner.base, "build_operational_persistence_quantile_fallback", persistence), \
                mock.patch.object(slot_runner.base, "_atomic_frame"):
            point, _, meta = slot_runner._with_lightgbm(
                config, spec, target, "06", pd.DataFrame({"price_da": []}), Path(tmp), "stem", lstm, quantiles,
                quantiles=(0.5,),
            )
        np.testing.assert_allclose(point["y_pred"], 0.7 * 200 + 0.3 * 100)
        np.testing.assert_allclose(persistence.call_args.kwargs["point_forecast"]["y_pred"], 170.0)
        self.assertTrue(meta["used"])
        self.assertEqual(meta["weight_lightgbm"], 0.7)
        self.assertAlmostEqual(meta["weight_lstm"], 0.3)
        self.assertEqual(meta["lightgbm_mean_eur_per_mwh"], 200.0)

    def test_forecast_needs_the_96_mtus_in_order(self):
        config = load_operational_config(REPO)
        spec = get_slot("d3_1200")
        target = date(2026, 12, 21)
        index = make_delivery_index([target])
        with self.assertRaises(ValueError):
            lightgbm_slots.forecast(config, spec, pd.DataFrame(), target, index[:95])
        with self.assertRaises(ValueError):
            lightgbm_slots.forecast(config, spec, pd.DataFrame(), target, index[::-1])


if __name__ == "__main__":
    unittest.main()
