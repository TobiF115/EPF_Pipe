"""FCR capacity prices (regelleistung.net) as Chronos-2 covariate.

No slot uses FCR yet (no gain in the 09:00/11:00 backtest); the slot tests
install the FCR models of that backtest (``FCR_MODELS``) temporarily.
"""

from __future__ import annotations

import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from pipeline import fcr
from pipeline.chronos2 import ensemble, infer
from pipeline.lstm_custom_loss.slots import get_slot
from pipeline.operational import slot_runner
from tests.test_chronos2_ensemble import DAY, chronos_frame, config, lstm_frames, write_store

BERLIN = ZoneInfo("Europe/Berlin")
PRICES = [40.0, 104.0, 100.0, 36.0, 68.0, 70.0]   # EUR/MW per 4-hour block
# FCR models as they would serve 09:00 / 11:00, each with the current model as fallback
FCR_MODELS = {
    "d1_0900": ensemble.ChronosModel("d1_0900_fcr", "weather_calendar_fcr", 1, chronos_only=True,
                                     fallback=ensemble.SLOT_MODELS["d1_0900"]),
    "d1_1100": ensemble.ChronosModel("d1_1100_fcr", "full_fcr", fallback=ensemble.SLOT_MODELS["d1_1100"]),
}


def raw_day(day: date, german=PRICES) -> pd.DataFrame:
    names = [f"NEGPOS_{h:02d}_{h + 4:02d}" for h in range(0, 24, 4)]
    return pd.DataFrame({
        "DATE_FROM": pd.Timestamp(day), "DATE_TO": pd.Timestamp(day), "PRODUCT_TYPE": "FCR",
        "PRODUCTNAME": names, "CROSSBORDER_SETTLEMENTCAPACITY_PRICE_[EUR/MW]": 3382.0, fcr.PRICE_COLUMN: german,
    })


class DaySeriesTests(unittest.TestCase):
    def test_blocks_map_to_local_quarter_hours(self):
        series = fcr.day_series(date(2026, 12, 7), raw_day(date(2026, 12, 7)), "Europe/Berlin")
        self.assertEqual(len(series), 96)
        self.assertEqual(series.name, "fcr")
        hours = np.asarray(series.index.hour)
        for block, price in enumerate(PRICES):
            self.assertTrue(np.allclose(series[hours // 4 == block], price / 4))   # EUR/MW/h
        self.assertEqual(str(series.index[0]), "2026-12-07 00:00:00+01:00")

    def test_dst_days_follow_the_local_clock(self):
        spring = fcr.day_series(date(2026, 3, 29), raw_day(date(2026, 3, 29)), "Europe/Berlin")
        autumn = fcr.day_series(date(2026, 10, 25), raw_day(date(2026, 10, 25)), "Europe/Berlin")
        self.assertEqual((len(spring), len(autumn)), (92, 100))
        self.assertEqual(int((spring == PRICES[0] / 4).sum()), 12)    # 00:00-04:00 has 3 hours
        self.assertEqual(int((autumn == PRICES[0] / 4).sum()), 20)    # ... and 5 hours
        self.assertTrue(np.allclose(spring.loc["2026-03-29 04:00":"2026-03-29 07:45"], PRICES[1] / 4))

    def test_block_without_german_price_stays_missing(self):
        german = ["-", *PRICES[1:]]
        series = fcr.day_series(date(2026, 12, 7), raw_day(date(2026, 12, 7), german), "Europe/Berlin")
        self.assertTrue(series.iloc[:16].isna().all())
        self.assertTrue(np.allclose(series.iloc[16:32], PRICES[1] / 4))

    def test_unpublished_day_and_bad_files(self):
        empty = raw_day(date(2026, 12, 7)).iloc[0:0]
        with self.assertRaises(fcr.FcrUnavailableError):
            fcr.day_series(date(2026, 12, 7), empty, "Europe/Berlin")
        with self.assertRaisesRegex(ValueError, "other delivery days"):
            fcr.day_series(date(2026, 12, 8), raw_day(date(2026, 12, 7)), "Europe/Berlin")
        bad = raw_day(date(2026, 12, 7))
        bad.loc[0, "PRODUCTNAME"] = "NEGPOS_00_08"
        with self.assertRaisesRegex(ValueError, "block"):
            fcr.day_series(date(2026, 12, 7), bad, "Europe/Berlin")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            fcr.day_series(date(2026, 12, 7), raw_day(date(2026, 12, 7)).iloc[:5], "Europe/Berlin")

    def test_fetch_skips_unpublished_days(self):
        def download(day, **kwargs):
            return raw_day(day) if day < date(2026, 12, 9) else raw_day(day).iloc[0:0]

        with patch.object(fcr, "download_day", download):
            frame = fcr.fetch_fcr(pd.Timestamp("2026-12-07", tz="Europe/Berlin"),
                                  pd.Timestamp("2026-12-09", tz="Europe/Berlin"), pause_seconds=0)
        self.assertEqual(sorted(set(frame.index.date)), [date(2026, 12, 7), date(2026, 12, 8)])
        self.assertEqual(list(frame.columns), ["fcr"])


class ModelTests(unittest.TestCase):
    def test_fcr_slots_and_fallbacks(self):
        at_0900, at_1100 = FCR_MODELS["d1_0900"], FCR_MODELS["d1_1100"]
        self.assertTrue(at_0900.uses_fcr and at_1100.uses_fcr and not at_0900.uses_load and at_1100.uses_load)
        self.assertEqual((at_0900.fallback.slot, at_0900.fallback.covariates), ("d1_0700_0900", "weather_calendar"))
        self.assertEqual((at_1100.fallback.slot, at_1100.fallback.covariates), ("d1_1100", "full"))
        self.assertTrue(at_0900.chronos_only and not at_1100.chronos_only)
        self.assertFalse(any(model.uses_fcr for model in ensemble.SLOT_MODELS.values()))   # not deployed
        for model in [*ensemble.SLOT_MODELS.values(), *FCR_MODELS.values()]:
            self.assertEqual(model.uses_fcr, model.fallback is not None)
            self.assertIn(model.covariates, infer.COVARIATE_SETS)
            self.assertEqual("fcr" in infer.COVARIATE_SETS[model.covariates], model.uses_fcr)

    def test_run_chronos_passes_the_fcr_cache(self):
        calls = []

        def fake_run(command, **kwargs):
            calls.append(command)
            output = Path(command[command.index("--output") + 1])
            chronos_frame().to_csv(output)
            output.with_suffix(".json").write_text("{}", encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        kwargs = dict(
            repo_root=Path("."), target_date=DAY, forecast_time=datetime(2026, 11, 19, 8, 40, tzinfo=BERLIN),
            price_csv=Path("p.csv"), load_csv=Path("l.csv"), exaa_csv=None, icon_dir=Path("icon"),
            era5_dir=None, runs=("06",), icon_ready_minutes=85,
        )
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(ensemble, "chronos_python", lambda root: Path(__file__)), \
                patch.object(ensemble, "model_dir", lambda root, slot: Path(__file__).parent), \
                patch.object(ensemble.Path, "is_file", lambda self: True), \
                patch.object(ensemble.subprocess, "run", fake_run), \
                patch.dict(ensemble.SLOT_MODELS, FCR_MODELS):
            ensemble.run_chronos(slot="d1_0900", output_csv=Path(tmp) / "a.csv", fcr_csv=Path("f.csv"), **kwargs)
            ensemble.run_chronos(slot="d1_0900", output_csv=Path(tmp) / "b.csv",
                                 model=FCR_MODELS["d1_0900"].fallback, **kwargs)
            with self.assertRaisesRegex(ValueError, "FCR cache"):
                ensemble.run_chronos(slot="d1_1100", output_csv=Path(tmp) / "c.csv", **kwargs)
        with_fcr, without = calls
        self.assertEqual(with_fcr[with_fcr.index("--fcr-csv") + 1], "f.csv")
        self.assertEqual(with_fcr[with_fcr.index("--covariates") + 1], "weather_calendar_fcr")
        self.assertNotIn("--load-csv", with_fcr)
        self.assertNotIn("--fcr-csv", without)
        self.assertEqual(without[without.index("--covariates") + 1], "weather_calendar")


class SlotFallbackTests(unittest.TestCase):
    def run_slot(self, slot, load_fcr):
        calls = []

        def fake_chronos(**kwargs):
            calls.append(kwargs)
            return chronos_frame(), {"total_seconds": 1}

        spec = get_slot(slot)
        point, quantiles = lstm_frames(100.0)
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(slot_runner, "load_fcr", load_fcr), \
                patch.object(ensemble, "run_chronos", fake_chronos), \
                patch.dict(ensemble.SLOT_MODELS, FCR_MODELS):
            result = slot_runner._with_chronos(
                config(), spec, DAY, "06", Path(tmp), "stem", point, quantiles,
                forecast_time=datetime(2026, 11, 19, 8, 40, tzinfo=BERLIN),
            )
        return calls, result

    def test_fcr_model_when_published(self):
        calls, (_, _, info) = self.run_slot("d1_0900", lambda *a: Path("fcr.csv"))
        self.assertEqual(calls[0]["model"].slot, "d1_0900_fcr")
        self.assertEqual(calls[0]["fcr_csv"], Path("fcr.csv"))
        self.assertTrue(info["used"])
        self.assertIsNone(info["fcr_fallback"])

    def test_model_without_fcr_when_unpublished(self):
        def unavailable(*args):
            raise RuntimeError("FCR capacity prices failed after 1 attempts")

        for slot, fallback in (("d1_0900", "d1_0700_0900"), ("d1_1100", "d1_1100")):
            with self.subTest(slot=slot):
                calls, (_, _, info) = self.run_slot(slot, unavailable)
                self.assertEqual(calls[0]["model"].slot, fallback)
                self.assertIsNone(calls[0]["fcr_csv"])
                self.assertTrue(info["used"])
                self.assertEqual(info["covariates"], FCR_MODELS[slot].fallback.covariates)
                self.assertIn("FCR", info["fcr_fallback"])

    def test_load_fcr_polls_until_the_cut_off(self):
        retries = []

        def fake_retry(label, operation, attempts=3, retry_seconds=300):
            retries.append((label, attempts, retry_seconds))
            return operation()

        with tempfile.TemporaryDirectory() as tmp:
            cfg = SimpleNamespace(exaa_price_cache_dir=Path(tmp) / "exaa", timezone="Europe/Berlin")
            fetched = []

            def fake_fetch(start, end, **kwargs):
                fetched.append((start.date(), end.date()))
                index = pd.date_range(start, end + pd.Timedelta(days=1), freq="15min", inclusive="left")
                return pd.DataFrame({"fcr": 10.0}, index=index.rename("timestamp"))

            now = datetime(2026, 11, 19, 8, 35, tzinfo=BERLIN)
            with patch.object(slot_runner, "fetch_fcr", fake_fetch), \
                    patch.object(slot_runner, "_now", lambda: now), \
                    patch.object(slot_runner.base, "_fetch_retry", fake_retry):
                path = slot_runner.load_fcr(cfg, get_slot("d1_0900"), DAY)
            self.assertEqual(path, Path(tmp) / "fcr" / "fcr_capacity.csv")
            self.assertTrue(path.is_file())
        # 08:35 -> cut-off 08:45: one attempt per minute (11), first fetch covers the context
        self.assertEqual(retries, [("FCR capacity prices", 11, 60)])
        self.assertEqual(fetched, [(date(2026, 10, 28), DAY)])


class InferFcrTests(unittest.TestCase):
    def build(self, forecast_time: str):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stamps = pd.date_range("2026-11-09 23:00", "2026-11-20 22:45", freq="15min", tz="UTC", name="timestamp")
            pd.DataFrame({"price_da": 50.0}, index=stamps).to_csv(root / "prices.csv")
            pd.DataFrame({"fcr": np.arange(len(stamps), dtype=float)}, index=stamps).to_csv(root / "fcr.csv")
            write_store(root / "icon", [("2026-11-20", "2026-11-19", "00")], 1.0)
            args = infer.build_parser().parse_args([
                "--model-dir", "m", "--covariates", "weather_calendar_fcr", "--target-date", "2026-11-20",
                "--forecast-time", forecast_time, "--price-csv", str(root / "prices.csv"),
                "--fcr-csv", str(root / "fcr.csv"), "--icon-dir", str(root / "icon"), "--runs", "00",
                "--context-steps", "192", "--output", "x.csv",
            ])
            return infer.build_inputs(args), stamps

    def test_fcr_of_the_target_day_is_a_known_future_covariate(self):
        (inputs, future_index, _), stamps = self.build("2026-11-19T08:40:00+01:00")
        start = stamps.get_loc(future_index[0])
        self.assertTrue(np.allclose(inputs["future_covariates"]["fcr"], np.arange(start, start + 96)))
        self.assertEqual(len(inputs["past_covariates"]["fcr"]), 192)

    def test_fcr_before_its_publication_is_refused(self):
        with self.assertRaisesRegex(AssertionError, "fcr after forecast time"):
            self.build("2026-11-19T08:20:00+01:00")


if __name__ == "__main__":
    unittest.main()
