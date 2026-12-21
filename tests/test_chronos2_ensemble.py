"""Chronos-2 in the slots: LSTM ensemble at D-1 11:00/12:00, alone at D-3/D-2 12:00 and D-1 07:00/09:00."""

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

from pipeline.chronos2 import ensemble, infer
from pipeline.chronos2.data import CALENDAR, WEATHER, calendar_covariates
from pipeline.delivery_index import make_delivery_index
from pipeline.lstm_custom_loss.slots import get_slot
from pipeline.operational import slot_runner

REPO_ROOT = Path(__file__).resolve().parents[1]
DAY = date(2026, 11, 20)
LEVELS = (0.1, 0.25, 0.5, 0.75, 0.9)
BERLIN = ZoneInfo("Europe/Berlin")


def lstm_frames(level: float = 100.0, day: date = DAY) -> tuple[pd.DataFrame, pd.DataFrame]:
    index = make_delivery_index([day])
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
        timezone="Europe/Berlin",
        delete_dwd_raw_after_preprocess=True,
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
            self.assertEqual(ensemble.chronos_weight("d1_1100"), 0.7)
            self.assertEqual(ensemble.chronos_weight("d1_1200"), 1.0)
            self.assertEqual(ensemble.chronos_weight(), 1.0)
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
            for slot in ("d1_1100", "d1_1200", "d3_1200", "d2_1200", "d1_0700", "d1_0900"):
                self.assertTrue(ensemble.enabled_for(slot), slot)
            self.assertFalse(ensemble.enabled_for("d1_0800") or ensemble.enabled_for("d1_1000"))
        with patch.dict(os.environ, {"CHRONOS2_ENSEMBLE": "false"}):
            self.assertFalse(ensemble.enabled_for("d1_1100"))
        with patch.dict(os.environ, {"CHRONOS2_WEIGHT": "1.5"}):
            with self.assertRaises(ValueError):
                ensemble.chronos_weight()


    def test_chronos_only_slots(self):
        clean = {"CHRONOS2_WEIGHT": "", **{f"CHRONOS2_WEIGHT_{s.upper()}": "" for s in ensemble.SLOT_MODELS}}
        only = ("d3_1200", "d2_1200", "d1_0700", "d1_0900")
        with patch.dict(os.environ, {**clean, "CHRONOS2_WEIGHT": "0.5"}):
            for slot in only:
                model = ensemble.SLOT_MODELS[slot]
                self.assertTrue(model.chronos_only)
                self.assertEqual(model.covariates, "weather_calendar")
                self.assertEqual(model.horizon_days, get_slot(slot).horizon_days)
                # the ensemble weight does not touch the Chronos-only slots
                self.assertEqual(ensemble.chronos_weight(slot), 1.0)
            self.assertEqual(ensemble.chronos_weight("d1_1100"), 0.5)
        with patch.dict(os.environ, {**clean, "CHRONOS2_WEIGHT_D2_1200": "0.7"}):
            self.assertEqual(ensemble.chronos_weight("d2_1200"), 0.7)
        self.assertEqual(ensemble.SLOT_MODELS["d1_0700"].slot, ensemble.SLOT_MODELS["d1_0900"].slot)

    def test_weight_one_is_chronos(self):
        point, quantiles = lstm_frames(100.0)
        weights = ensemble.mtu_weights(point.index, 1.0, 6)
        out_point, out_q = ensemble.combine(point, quantiles, chronos_frame(200.0), weights)
        self.assertTrue(np.allclose(out_point["y_pred"], 200.0))
        self.assertTrue(np.allclose(out_q["q0.100"], 160.0))

    def test_run_chronos_command(self):
        """The Chronos-only models get the horizon and ICON-EU stores, but no load cache."""
        calls = []

        def fake_run(command, **kwargs):
            calls.append(command)
            output = Path(command[command.index("--output") + 1])
            frame = chronos_frame()
            frame.to_csv(output)
            output.with_suffix(".json").write_text("{}", encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(ensemble, "chronos_python", lambda root: Path(__file__)), \
                patch.object(ensemble, "model_dir", lambda root, slot: REPO_ROOT / "results/operational/chronos2/d1_1100/model"), \
                patch.object(ensemble.subprocess, "run", fake_run):
            ensemble.run_chronos(
                repo_root=REPO_ROOT, slot="d3_1200", target_date=DAY,
                forecast_time=datetime(2026, 11, 17, 11, 30, tzinfo=BERLIN),
                price_csv=Path("p.csv"), load_csv=Path("l.csv"), exaa_csv=None,
                icon_dir=Path("icon"), era5_dir=None, runs=("06", "09"), icon_ready_minutes=85,
                output_csv=Path(tmp) / "out.csv", icon_eu_dirs=[Path("eu1"), Path("eu2"), Path("eu3")],
                icon_eu_runs=("06", "00"), icon_eu_ready_minutes=205,
            )
        command = calls[0]
        self.assertNotIn("--load-csv", command)
        self.assertEqual(command[command.index("--covariates") + 1], "weather_calendar")
        self.assertEqual(command[command.index("--horizon-days") + 1], "3")
        start = command.index("--icon-eu-dir") + 1
        self.assertEqual(command[start:start + 3], ["eu1", "eu2", "eu3"])
        self.assertEqual(command[command.index("--icon-eu-ready-minutes") + 1], "205")


class CalendarTests(unittest.TestCase):
    def test_weekday_and_holiday_dummies_follow_the_local_day(self):
        index = pd.date_range("2026-12-24 22:45", periods=3, freq="15min", tz="UTC")
        frame = calendar_covariates(index)
        self.assertEqual(tuple(frame.columns), CALENDAR)
        self.assertTrue(np.allclose(frame[[f"weekday_{d}" for d in range(7)]].sum(axis=1), 1.0))
        # 23:45 local on 24.12. (Thursday), then 00:00/00:15 on 25.12. (Friday, holiday)
        self.assertEqual(frame["weekday_3"].tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(frame["weekday_4"].tolist(), [0.0, 1.0, 1.0])
        self.assertEqual(frame["is_holiday"].tolist(), [0.0, 1.0, 1.0])
        self.assertEqual(calendar_covariates(pd.DatetimeIndex(["2026-10-03 10:00"], tz="UTC"))["is_holiday"].iloc[0], 1.0)


def write_store(directory: Path, days: list[tuple[str, str, str]], value: float) -> None:
    """Consolidated ICON history (delivery day, issue day, run) with constant values."""
    directory.mkdir(parents=True, exist_ok=True)
    for variable, freq in (("u10", "1h"), ("v10", "1h"), ("ASWDIR_S", "15min"), ("ASWDIFD_S", "15min")):
        parts = []
        for delivery, issue, run in days:
            start = pd.Timestamp(delivery).tz_localize("Europe/Berlin").tz_convert("UTC")
            stamps = pd.date_range(start, start + pd.Timedelta(days=1), freq=freq, inclusive="left")
            part = pd.DataFrame({"delivery_date": delivery, "issue_date": issue, "run_hour": run, "timestamp": stamps})
            for c in range(5):
                part[f"cluster_{c}"] = value
            parts.append(part)
        pd.concat(parts, ignore_index=True).to_parquet(directory / f"{variable}.parquet")


class InferHorizonTests(unittest.TestCase):
    """D-2 input: context through D-2, two forecast days, ICON-D2 where published, else ICON-EU."""

    def test_two_day_forecast_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stamps = pd.date_range("2026-10-25 23:00", "2026-11-20 22:45", freq="15min", tz="UTC", name="timestamp")
            pd.DataFrame({"price_da": np.arange(len(stamps), dtype=float)}, index=stamps).to_csv(root / "prices.csv")
            icon_days = [(str(d.date()), str((d - pd.Timedelta(days=1)).date()), "06")
                         for d in pd.date_range("2026-10-28", "2026-11-19")]
            icon_days += [("2026-11-19", "2026-11-18", "12"),   # complete 13:25 UTC: too new
                          ("2026-11-20", "2026-11-19", "06")]   # issued after the forecast time
            write_store(root / "icon", icon_days, 1.0)
            write_store(root / "eu2", [("2026-11-20", "2026-11-18", "06")], 2.0)
            args = infer.build_parser().parse_args([
                "--model-dir", "m", "--covariates", "weather_calendar", "--target-date", "2026-11-20",
                "--forecast-time", "2026-11-18T11:30:00+01:00", "--price-csv", str(root / "prices.csv"),
                "--icon-dir", str(root / "icon"), "--runs", "12", "06",
                "--icon-eu-dir", str(root / "missing"), str(root / "eu2"),
                "--horizon-days", "2", "--context-steps", "1024", "--output", "x.csv",
            ])
            inputs, future_index, info = infer.build_inputs(args)
        self.assertEqual(len(future_index), 192)
        self.assertEqual(str(future_index[0].tz_convert("Europe/Berlin").date()), "2026-11-19")
        self.assertEqual(set(inputs["future_covariates"]), set(WEATHER) | set(CALENDAR))
        self.assertNotIn("load_fc", inputs["past_covariates"])
        radiation = inputs["future_covariates"]["rad_c0"]
        self.assertTrue(np.allclose(radiation[:96], 2.0) and np.allclose(radiation[96:], 4.0))  # direct + diffuse
        self.assertTrue(np.allclose(inputs["future_covariates"]["weekday_4"][96:], 1.0))       # 20.11. = Friday
        self.assertTrue(np.allclose(inputs["future_covariates"]["weekday_3"][:96], 1.0))
        self.assertEqual(len(inputs["target"]), 1024)
        self.assertFalse(np.isnan(inputs["target"][-96:]).any())
        # context ends with the prices of 18.11.; the 19.11. prices (published later) stay out
        self.assertEqual(inputs["target"][-1], np.float32(stamps.get_loc(pd.Timestamp("2026-11-18 22:45", tz="UTC"))))
        self.assertEqual(info["forecast_day_weather_runs_utc"],
                         {"2026-11-19": "2026-11-18T06:00:00+00:00", "2026-11-20": "2026-11-18T06:00:00+00:00"})

    def test_missing_forecast_day_weather_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stamps = pd.date_range("2026-11-01 23:00", "2026-11-18 22:45", freq="15min", tz="UTC", name="timestamp")
            pd.DataFrame({"price_da": 50.0}, index=stamps).to_csv(root / "prices.csv")
            write_store(root / "icon", [("2026-11-18", "2026-11-17", "06"), ("2026-11-19", "2026-11-18", "06")], 1.0)
            args = infer.build_parser().parse_args([
                "--model-dir", "m", "--covariates", "weather_calendar", "--target-date", "2026-11-20",
                "--forecast-time", "2026-11-18T11:30:00+01:00", "--price-csv", str(root / "prices.csv"),
                "--icon-dir", str(root / "icon"), "--horizon-days", "2", "--context-steps", "192",
                "--output", "x.csv",
            ])
            with self.assertRaisesRegex(ValueError, "2026-11-19 .. 2026-11-20"):
                infer.build_inputs(args)


class ForecastDayWeatherTests(unittest.TestCase):
    def test_d3_prepares_only_days_without_published_icon_d2(self):
        spec = get_slot("d3_1200")
        target = date(2026, 12, 10)
        cfg = SimpleNamespace(repo_root=REPO_ROOT, delete_dwd_raw_after_preprocess=True)
        prepared = []
        with patch.object(slot_runner, "_icon_d2_published", lambda c, day, t: day == date(2026, 12, 8)), \
                patch.object(slot_runner.icon_eu, "icon_eu_delivery_available", lambda *a, **k: False), \
                patch.object(slot_runner.icon_eu, "prepare_target_icon_eu",
                             lambda c, day, **kw: prepared.append((day, kw["horizon_days"], kw["issue_date"], kw["run_hour"]))):
            stores = slot_runner.prepare_forecast_day_weather(
                cfg, spec, target, date(2026, 12, 7), "06", datetime(2026, 12, 7, 11, 30, tzinfo=BERLIN),
            )
        # 08.12. is covered by ICON-D2 of 07.12.; 09.12. (lead 2) comes from the same ICON-EU run
        self.assertEqual(prepared, [(date(2026, 12, 9), 2, date(2026, 12, 7), "06")])
        self.assertEqual([p.parent.name for p in stores], ["lead_d1", "lead_d2", "lead_d3"])

    def test_icon_d2_published_respects_the_run_time(self):
        cfg = SimpleNamespace(icon_cluster_dir=lambda c: REPO_ROOT / "data/icon/c5", timezone="Europe/Berlin")
        # 05.12. has the 03/06/09 UTC runs of 04.12.; 03 UTC is complete at 04:25 UTC
        self.assertFalse(slot_runner._icon_d2_published(cfg, date(2026, 12, 5), datetime(2026, 12, 4, 5, 0, tzinfo=BERLIN)))
        self.assertTrue(slot_runner._icon_d2_published(cfg, date(2026, 12, 5), datetime(2026, 12, 4, 5, 30, tzinfo=BERLIN)))


class _SlotCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_slot(self, slot: str, clock: tuple[int, int], level: float = 100.0, day: date = DAY):
        spec = get_slot(slot)
        point, quantiles = lstm_frames(level, day)
        return point, quantiles, slot_runner._with_chronos(
            config(), spec, day, "06", self.out, "stem", point, quantiles,
            forecast_time=datetime.combine(spec.issue_day(day), datetime.min.time().replace(hour=clock[0], minute=clock[1]), BERLIN),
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

    def _chronos_frame(self, day: date = DAY) -> pd.DataFrame:
        index = make_delivery_index([day])
        frame = pd.DataFrame({"y_pred": np.linspace(50.0, 150.0, 96)}, index=index)
        for level in ensemble.CHRONOS_LEVELS:
            frame[f"q{level:.3f}"] = frame["y_pred"] + 100.0 * (level - 0.5)
        return frame

    def test_without_lstm_chronos_is_submitted_alone(self):
        spec = get_slot("d1_1100")
        chronos = self._chronos_frame()
        model = ensemble.SLOT_MODELS["d1_1100"]
        with patch.object(slot_runner, "_run_slot_chronos", return_value=(chronos, {}, model, None)):
            point, quantiles, info = slot_runner._with_chronos(
                config(), spec, DAY, "06", self.out, "stem", None, None,
                forecast_time=datetime(2026, 12, 1, 10, 30, tzinfo=BERLIN),
                quantiles=(0.9, 0.1, 0.5), lstm_error="ValueError: features",
            )
        np.testing.assert_allclose(point["y_pred"], chronos["y_pred"])
        self.assertTrue(point["y_true"].isna().all())
        self.assertEqual(list(quantiles.columns), ["q0.100", "q0.500", "q0.900"])
        np.testing.assert_allclose(quantiles["q0.900"], chronos["y_pred"] + 40.0)
        self.assertTrue(info["used"])
        self.assertEqual(info["weight_chronos2"], 1.0)
        self.assertEqual(info["lstm_error"], "ValueError: features")
        self.assertFalse((self.out / "stem_lstm.csv").exists())

    def test_without_lstm_chronos_failure_fails_the_slot(self):
        with patch.object(slot_runner, "_run_slot_chronos", side_effect=RuntimeError("no interpreter")):
            with self.assertRaisesRegex(RuntimeError, "both failed"):
                slot_runner._with_chronos(
                    config(), get_slot("d1_0700"), DAY, "03", self.out, "stem", None, None,
                    forecast_time=datetime(2026, 12, 1, 6, 30, tzinfo=BERLIN),
                    quantiles=(0.5,), lstm_error="ValueError: features",
                )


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

    @unittest.skipUnless(
        all((ensemble.model_dir(REPO_ROOT, m.slot) / "adapter_config.json").is_file()
            for m in ensemble.SLOT_MODELS.values() if m.chronos_only)
        and (REPO_ROOT / "data/icon_eu/lead_d3/c5/u10.parquet").is_file(),
        "Chronos-only models or ICON-EU stores missing",
    )
    def test_real_chronos_only_runs(self):
        """D-1 09:00 (ICON-D2 06Z), D-2 and D-3 12:00 issued on 04.12. (ICON-D2 + ICON-EU 06Z)."""
        for slot, clock, day in (("d1_0900", (8, 40), DAY), ("d2_1200", (11, 30), date(2026, 12, 6)),
                                 ("d3_1200", (11, 30), date(2026, 12, 7))):
            with self.subTest(slot=slot):
                _, _, (out_point, out_q, info) = self.run_slot(slot, clock, level=150.0, day=day)
                self.assertTrue(info["used"], info)
                self.assertEqual(info["weight_chronos2"], 1.0)
                chronos = pd.read_csv(self.out / "stem_chronos2.csv")
                self.assertEqual(len(chronos), 96)
                self.assertEqual(chronos["delivery_date"].iloc[0], day.isoformat())
                self.assertTrue(np.allclose(out_point["y_pred"].to_numpy(), chronos["y_pred"].to_numpy()))
                details = info["chronos2"]
                self.assertEqual(details["covariates"][-1], "is_holiday")
                self.assertEqual(details["horizon_days"], get_slot(slot).horizon_days)
                self.assertEqual(len(details["forecast_day_weather_runs_utc"]), get_slot(slot).horizon_days)

    def test_exaa_model_refuses_before_publication(self):
        """EXAA counts as public from 11:15 on D-1; an earlier run must not use it."""
        _, _, (_, _, info) = self.run_slot("d1_1200", (11, 0))
        self.assertFalse(info["used"])
        self.assertIn("exaa after forecast time", info["error"])


if __name__ == "__main__":
    unittest.main()
