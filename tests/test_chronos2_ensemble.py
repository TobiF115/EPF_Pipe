"""LSTM + Chronos-2 ensemble of the D-1 11:00/12:00 slots."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from pipeline.chronos2 import ensemble
from pipeline.delivery_index import make_delivery_index
from pipeline.lstm_custom_loss.slots import get_slot
from pipeline.operational import slot_runner

REPO_ROOT = Path(__file__).resolve().parents[1]
DAY = date(2026, 11, 20)
LEVELS = (0.1, 0.25, 0.5, 0.75, 0.9)
BERLIN = ZoneInfo("Europe/Berlin")


def lstm_frames(level: float = 100.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    index = make_delivery_index([DAY])
    point = pd.DataFrame({"y_pred": np.full(96, level), "y_true": np.nan}, index=index)
    quantiles = point[["y_true"]].copy()
    for q, offset in zip(LEVELS, (-20, -10, 0, 10, 20)):
        quantiles[f"q{q:.3f}"] = level + offset
    return point, quantiles


def chronos_frame(level: float = 200.0) -> pd.DataFrame:
    frame = pd.DataFrame(index=make_delivery_index([DAY]))
    for q in ensemble.CHRONOS_LEVELS:
        frame[f"q{q:.3f}"] = level + 100 * (q - 0.5)
    frame.insert(0, "y_pred", frame["q0.500"])
    return frame


def config() -> SimpleNamespace:
    return SimpleNamespace(
        repo_root=REPO_ROOT,
        entsoe_price_cache_dir=REPO_ROOT / "data/market/entsoe",
        entsoe_load_cache_dir=REPO_ROOT / "data/market/entsoe",
        exaa_price_cache_dir=REPO_ROOT / "data/market/exaa",
        icon_cluster_dir=lambda clusters: REPO_ROOT / "data/icon" / f"c{clusters}",
    )


class EnsembleMathTests(unittest.TestCase):
    def test_combine_weights_point_and_quantiles(self):
        point, quantiles = lstm_frames(100.0)
        out_point, out_q = ensemble.combine(point, quantiles, chronos_frame(200.0), 0.5)
        self.assertTrue(np.allclose(out_point["y_pred"], 150.0))
        self.assertTrue(np.allclose(out_q["q0.500"], out_point["y_pred"]))
        # q0.1: LSTM 80, Chronos 200 - 40 = 160 -> 120
        self.assertTrue(np.allclose(out_q["q0.100"], 120.0))
        self.assertTrue(np.allclose(out_q["q0.900"], 0.5 * 120 + 0.5 * 240))
        values = out_q[[f"q{q:.3f}" for q in LEVELS]].to_numpy()
        self.assertTrue((np.diff(values, axis=1) >= 0).all())

    def test_weight_zero_keeps_lstm(self):
        point, quantiles = lstm_frames()
        out_point, out_q = ensemble.combine(point, quantiles, chronos_frame(), 0.0)
        pd.testing.assert_frame_equal(out_point, point)
        pd.testing.assert_frame_equal(out_q, quantiles)

    def test_night_hours_chronos_only(self):
        point, quantiles = lstm_frames(100.0)
        weights = ensemble.mtu_weights(point.index, 0.6, 6)
        self.assertTrue(np.all(weights[:24] == 1.0) and np.all(weights[24:] == 0.6))
        out_point, out_q = ensemble.combine(point, quantiles, chronos_frame(200.0), weights)
        self.assertTrue(np.allclose(out_point["y_pred"].iloc[:24], 200.0))   # 00:00-05:45
        self.assertTrue(np.allclose(out_point["y_pred"].iloc[24:], 160.0))   # 0.4*100 + 0.6*200
        self.assertTrue(np.allclose(out_q["q0.100"].iloc[:24], 160.0))       # Chronos q0.1
        self.assertTrue((np.diff(out_q[[f"q{q:.3f}" for q in LEVELS]].to_numpy(), axis=1) >= 0).all())
        self.assertTrue(np.all(ensemble.mtu_weights(point.index, 0.6, 0) == 0.6))

    def test_quantiles_between_native_levels_and_out_of_range(self):
        chronos = chronos_frame(0.0)
        self.assertTrue(np.allclose(ensemble.quantiles_at(chronos, [0.125])["q0.125"], 100 * (0.125 - 0.5)))
        with self.assertRaisesRegex(ValueError, "outside"):
            ensemble.quantiles_at(chronos, [0.005])

    def test_combine_rejects_other_day(self):
        point, quantiles = lstm_frames()
        chronos = chronos_frame()
        chronos.index = make_delivery_index([date(2026, 11, 21)])
        with self.assertRaisesRegex(ValueError, "different MTUs"):
            ensemble.combine(point, quantiles, chronos, 0.5)

    def test_switch_and_slots(self):
        clean = {"CHRONOS2_WEIGHT": "", "CHRONOS2_WEIGHT_D1_1100": "", "CHRONOS2_WEIGHT_D1_1200": "",
                 "CHRONOS2_ONLY_UNTIL_HOUR": ""}
        with patch.dict(os.environ, clean):
            self.assertEqual(ensemble.chronos_weight("d1_1100"), 0.8)
            self.assertEqual(ensemble.chronos_weight("d1_1200"), 0.6)
            self.assertEqual(ensemble.chronos_weight(), 0.6)
            self.assertEqual(ensemble.chronos_only_until_hour(), 6)
        with patch.dict(os.environ, {**clean, "CHRONOS2_WEIGHT": "0.5"}):
            self.assertEqual(ensemble.chronos_weight("d1_1100"), 0.5)
            self.assertEqual(ensemble.chronos_weight("d1_1200"), 0.5)
        with patch.dict(os.environ, {**clean, "CHRONOS2_WEIGHT": "0.5", "CHRONOS2_WEIGHT_D1_1200": "0.7"}):
            self.assertEqual(ensemble.chronos_weight("d1_1100"), 0.5)
            self.assertEqual(ensemble.chronos_weight("d1_1200"), 0.7)
        with patch.dict(os.environ, {**clean, "CHRONOS2_WEIGHT_D1_1100": "1.2"}):
            with self.assertRaises(ValueError):
                ensemble.chronos_weight("d1_1100")
        with patch.dict(os.environ, {"CHRONOS2_ENSEMBLE": ""}):
            self.assertTrue(ensemble.enabled_for("d1_1100") and ensemble.enabled_for("d1_1200"))
            self.assertFalse(ensemble.enabled_for("d1_1000") or ensemble.enabled_for("d2_1200"))
        with patch.dict(os.environ, {"CHRONOS2_ENSEMBLE": "false"}):
            self.assertFalse(ensemble.enabled_for("d1_1100"))
        with patch.dict(os.environ, {"CHRONOS2_WEIGHT": "1.5"}):
            with self.assertRaises(ValueError):
                ensemble.chronos_weight()


class _SlotCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_slot(self, slot: str, clock: tuple[int, int], level: float = 100.0):
        point, quantiles = lstm_frames(level)
        return point, quantiles, slot_runner._with_chronos(
            config(), get_slot(slot), DAY, "06", self.out, "stem", point, quantiles,
            forecast_time=datetime(2026, 11, 19, *clock, tzinfo=BERLIN),
        )



class SlotIntegrationTests(_SlotCase):
    def test_chronos_failure_keeps_lstm(self):
        def broken(**kwargs):
            raise RuntimeError("no interpreter")

        with patch.object(ensemble, "run_chronos", broken):
            point, quantiles, (out_point, out_q, info) = self.run_slot("d1_1100", (10, 30))
        pd.testing.assert_frame_equal(out_point, point)
        pd.testing.assert_frame_equal(out_q, quantiles)
        self.assertFalse(info["used"])
        self.assertIn("no interpreter", info["error"])
        self.assertTrue((self.out / "stem_lstm.csv").is_file())
        self.assertTrue((self.out / "stem_lstm_quantiles.csv").is_file())


CHRONOS_READY = (
    ensemble.chronos_python(REPO_ROOT).is_file()
    and (REPO_ROOT / "data/market/exaa/prices_exaa.csv").is_file()
    and (REPO_ROOT / "data/icon/c5/u10.parquet").is_file()
)


@unittest.skipUnless(CHRONOS_READY, "Chronos-2 environment or caches missing")
class RealChronosTests(_SlotCase):
    def test_real_runs(self):
        for slot, clock, last in (("d1_1100", (10, 30), "rad_c4"), ("d1_1200", (11, 20), "exaa")):
            with self.subTest(slot=slot):
                _, _, (out_point, out_q, info) = self.run_slot(slot, clock, level=150.0)
                self.assertTrue(info["used"], info)
                chronos = pd.read_csv(self.out / "stem_chronos2.csv")
                self.assertEqual(len(chronos), 96)
                self.assertEqual(info["weight_chronos2"], ensemble.chronos_weight(slot))
                weights = ensemble.mtu_weights(out_point.index, ensemble.chronos_weight(slot),
                                               ensemble.chronos_only_until_hour())
                expected = (1 - weights) * 150.0 + weights * chronos["y_pred"].to_numpy()
                self.assertTrue(np.allclose(out_point["y_pred"].to_numpy(), expected))
                self.assertEqual(info["chronos2"]["covariates"][-1], last)

    def test_exaa_model_refuses_before_publication(self):
        """EXAA counts as public from 11:15 on D-1; an earlier run must not use it."""
        _, _, (_, _, info) = self.run_slot("d1_1200", (11, 0))
        self.assertFalse(info["used"])
        self.assertIn("exaa after forecast time", info["error"])


if __name__ == "__main__":
    unittest.main()
