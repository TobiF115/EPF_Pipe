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

    def test_without_lstm_lightgbm_is_submitted_alone(self):
        config = load_operational_config(REPO)
        spec = get_slot("d3_1200")
        target = date(2026, 12, 21)
        index = make_delivery_index([target])
        lgb = pd.DataFrame({"y_pred": np.full(96, 200.0)}, index=index)
        info = {"train_window": ["2025-12-19", "2026-12-18"]}
        persistence = mock.Mock(return_value=(pd.DataFrame({"q0.500": np.full(96, 1.0)}, index=index), {"m": 1}))
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(lightgbm_slots, "forecast", return_value=(lgb, info)) as fc, \
                mock.patch.object(slot_runner.base, "build_operational_persistence_quantile_fallback", persistence), \
                mock.patch.object(slot_runner.base, "_atomic_frame") as frames:
            point, _, meta = slot_runner._with_lightgbm(
                config, spec, target, "06", pd.DataFrame({"price_da": []}), Path(tmp), "stem", None, None,
                quantiles=(0.5,), lstm_error="RuntimeError: boom",
            )
        self.assertTrue(fc.call_args.args[4].equals(index))
        np.testing.assert_allclose(point["y_pred"], 200.0)
        self.assertTrue(point["y_true"].isna().all())
        self.assertEqual(meta["submitted"], "lightgbm")
        self.assertEqual(meta["weight_lightgbm"], 1.0)
        self.assertEqual(meta["lstm_error"], "RuntimeError: boom")
        written = [c.args[0].name for c in frames.call_args_list]
        self.assertEqual(written, ["stem_lightgbm.csv"])

    def test_both_failing_raises(self):
        config = load_operational_config(REPO)
        spec = get_slot("d2_1200")
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(lightgbm_slots, "MODEL_ROOT", Path(tmp)):
            with self.assertRaisesRegex(RuntimeError, "both failed"):
                slot_runner._with_lightgbm(
                    config, spec, date(2026, 12, 20), "06", pd.DataFrame({"price_da": []}), Path(tmp), "stem",
                    None, None, quantiles=(0.5,), lstm_error="RuntimeError: boom",
                )

    def _run_pipeline(self, slot: str, lstm_side_effect, lightgbm_side_effect):
        """execute_slot_pipeline with market data, weather and the models mocked."""
        config = load_operational_config(REPO)
        spec = get_slot(slot)
        target = date(2026, 12, 21)
        index = make_delivery_index([target])
        challenge = mock.Mock(challenge_id="2", target_start=pd.Timestamp(target, tz="Europe/Berlin"),
                              quantiles=(0.5,))
        targets = mock.Mock(target_date=target, point=challenge, quantile=challenge,
                            target_start=challenge.target_start)
        lstm = pd.DataFrame({"y_pred": np.full(96, 100.0), "y_true": np.nan}, index=index)
        quant = pd.DataFrame({"q0.500": np.full(96, 100.0)}, index=index)
        module = mock.Mock(first_required_feature_day=mock.Mock(return_value=date(2026, 11, 1)))
        store = mock.Mock(has_pretrained=mock.Mock(return_value=True))
        persistence = mock.Mock(side_effect=lambda *a, **k: (k["point_forecast"][["y_pred"]].rename(
            columns={"y_pred": "q0.500"}), {"method": "persistence"}))
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(slot_runner, "slot_members", return_value=[("m", module)]), \
                mock.patch.object(slot_runner, "member_store", return_value=store), \
                mock.patch.object(slot_runner, "load_slot_market_data", return_value=(pd.DataFrame(), None, None)), \
                mock.patch.object(slot_runner, "prepare_slot_weather", return_value=(date(2026, 12, 18), "06")), \
                mock.patch.object(slot_runner, "slot_output_dir", return_value=Path(tmp)), \
                mock.patch.object(slot_runner, "_lstm_forecast",
                                  side_effect=lstm_side_effect or (lambda *a, **k: (lstm, quant, {}, {}, "ICON-EU 06Z D-3"))), \
                mock.patch.object(lightgbm_slots, "forecast",
                                  side_effect=lightgbm_side_effect or (lambda *a, **k: (
                                      pd.DataFrame({"y_pred": np.full(96, 200.0)}, index=index),
                                      {"train_window": ["a", "b"], "target_weather": "ICON-EU"}))), \
                mock.patch.object(slot_runner.base, "build_operational_persistence_quantile_fallback", persistence), \
                mock.patch.object(slot_runner, "_with_chronos",
                                  side_effect=lambda c, sp, t, r, o, st, f, q, **k: (f, q, {"used": True})) as chronos, \
                mock.patch.object(slot_runner, "build_point_payload", return_value={}), \
                mock.patch.object(slot_runner, "build_quantile_payload", return_value={}), \
                mock.patch.object(slot_runner, "atomic_write_json"), \
                mock.patch.object(slot_runner.base, "_payload_path", return_value=Path(tmp) / "p.json"), \
                mock.patch.object(slot_runner.base, "_atomic_frame"), \
                mock.patch.dict(os.environ, {"LIGHTGBM_WEIGHT_" + slot.upper(): "0.7"}):
            os.environ.pop("LIGHTGBM_D2_D3", None)
            result = slot_runner.execute_slot_pipeline(config, spec, targets, submit=False)
            if lightgbm_slots.enabled_for(slot):
                chronos.assert_not_called()
            else:
                chronos.assert_called_once()
        return result

    def test_pipeline_ensemble_and_mutual_fallback(self):
        both = self._run_pipeline("d3_1200", None, None)
        self.assertAlmostEqual(both["forecast_mean_eur_per_mwh"], 170.0)
        self.assertTrue(both["lightgbm"])

        no_lstm = self._run_pipeline("d3_1200", RuntimeError("LSTM boom"), None)
        self.assertAlmostEqual(no_lstm["forecast_mean_eur_per_mwh"], 200.0)
        self.assertTrue(no_lstm["lightgbm"])

        no_lgb = self._run_pipeline("d2_1200", None, RuntimeError("LightGBM boom"))
        self.assertAlmostEqual(no_lgb["forecast_mean_eur_per_mwh"], 100.0)
        self.assertFalse(no_lgb["lightgbm"])

        with self.assertRaisesRegex(RuntimeError, "both failed"):
            self._run_pipeline("d2_1200", RuntimeError("LSTM boom"), RuntimeError("LightGBM boom"))

    def test_other_slots_keep_lstm_failure_fatal_and_chronos(self):
        d1 = self._run_pipeline("d1_1100", None, None)
        self.assertAlmostEqual(d1["forecast_mean_eur_per_mwh"], 100.0)
        self.assertFalse(d1["lightgbm"])
        with self.assertRaisesRegex(RuntimeError, "LSTM boom"):
            self._run_pipeline("d1_1100", RuntimeError("LSTM boom"), None)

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
