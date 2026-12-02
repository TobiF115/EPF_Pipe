"""Tests for the submission slots of the custom-loss LSTMs."""

import tempfile
import unittest
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from pipeline.lstm_custom_loss.common import MODEL_ROOT, ModelStore, forecast_state, pretrain_state
from pipeline.lstm_custom_loss.slots import SLOTS, get_slot, slot_members
from pipeline.lstm_custom_loss.slots.features import (
    build_price_block,
    build_slot_matrices,
    fill_missing_target_load,
    price_lags,
)
from pipeline.lstm_custom_loss.slots.spec import SlotSpec
from pipeline.mlp.LSTM_exaa_enriched import SEVEN_DAY_AVERAGE_PRICE_COLUMN
from pipeline.operational.icon_eu import _quarter_hour_flux, cos_zenith, needed_leads
from tests.test_lstm_custom_loss import CONFIG
from tests.test_lstm_era5_online import _matrices

TZ = "Europe/Berlin"


def _prices(first: date, days: int, seed: int = 0) -> pd.DataFrame:
    """15-minute prices whose daily level encodes the day number (day k -> 100*k)."""
    index = pd.date_range(pd.Timestamp(first, tz=TZ), periods=days * 96, freq="15min")
    day_number = np.repeat(np.arange(days), 96).astype(float)
    noise = np.random.default_rng(seed).normal(0, 1, len(index))
    return pd.DataFrame({"price_da": 100.0 * day_number + noise}, index=index)


class SlotRegistryTests(unittest.TestCase):
    def test_all_requested_slots_exist_with_three_members(self):
        self.assertEqual(
            list(SLOTS),
            ["d3_1200", "d2_1200", "d1_0700", "d1_0800", "d1_0900", "d1_1000", "d1_1100", "d1_1200"],
        )
        model_dirs = set()
        for name in SLOTS:
            members = slot_members(name)
            self.assertEqual([m for m, _ in members], ["pretrained_only", "rolling_window", "adaptive"])
            for _, module in members:
                self.assertEqual(module.SLOT.name, name)
                model_dirs.add(Path(module.MODEL_DIR))
        self.assertEqual(len(model_dirs), 3 * len(SLOTS))

    def test_existing_d1_1200_models_keep_their_directories(self):
        dirs = {m: Path(mod.MODEL_DIR) for m, mod in slot_members("d1_1200")}
        self.assertEqual(dirs["adaptive"], MODEL_ROOT / "adaptive")
        self.assertEqual(get_slot("d1_1200").submission_stream, "lstm_custom_loss_mean")

    def test_information_sets(self):
        self.assertEqual([s.horizon_days for s in SLOTS.values()], [3, 2, 1, 1, 1, 1, 1, 1])
        self.assertEqual([n for n, s in SLOTS.items() if s.use_exaa], ["d1_1200"])
        self.assertEqual(get_slot("d2_1200").load_mode, "week_ahead")
        self.assertEqual(get_slot("d3_1200").load_mode, "week_ahead")
        self.assertEqual(get_slot("d1_0700").load_mode, "optional")
        self.assertEqual(get_slot("d1_1100").load_mode, "required")
        with self.assertRaises(ValueError):
            SlotSpec("x", "x", 2, time(12), use_exaa=True, load_mode="none", weather_model="icon-eu")

    def test_challenge_env_names(self):
        spec = get_slot("d2_1200")
        self.assertEqual(spec.point_challenge_env, "ENERGY_ARENA_POINT_CHALLENGE_ID_D2_1200")
        self.assertEqual(spec.quantile_challenge_env, "ENERGY_ARENA_QUANTILE_CHALLENGE_ID_D2_1200")

    def test_default_target_follows_deadline(self):
        spec = get_slot("d2_1200")
        before = datetime(2026, 12, 2, 11, 59, tzinfo=ZoneInfo(TZ))
        after = datetime(2026, 12, 2, 12, 1, tzinfo=ZoneInfo(TZ))
        self.assertEqual(spec.default_target(before), date(2026, 12, 4))
        self.assertEqual(spec.default_target(after), date(2026, 12, 5))


class WeatherRunTests(unittest.TestCase):
    def first_run(self, name, target):
        return get_slot(name).weather_runs(target, tz=TZ)[0]

    def test_icon_d2_runs_follow_daylight_saving_time(self):
        winter, summer = date(2026, 12, 10), date(2027, 6, 10)
        expected = {
            "d1_0700": ("03", "03"),
            "d1_0800": ("03", "03"),
            "d1_0900": ("06", "03"),  # 08 UTC in winter, 07 UTC in summer
            "d1_1000": ("06", "06"),
            "d1_1100": ("06", "06"),
            "d1_1200": ("09", "06"),  # newest run, also for the former fixed-06Z slot
        }
        for name, (w, s) in expected.items():
            self.assertEqual(self.first_run(name, winter), (winter - timedelta(days=1), w), name)
            self.assertEqual(self.first_run(name, summer), (summer - timedelta(days=1), s), name)

    def test_icon_eu_covers_d2_and_d3(self):
        target = date(2026, 12, 10)
        self.assertEqual(self.first_run("d2_1200", target), (date(2026, 12, 8), "06"))
        self.assertEqual(self.first_run("d3_1200", target), (date(2026, 12, 7), "06"))

    def test_now_excludes_unfinished_runs(self):
        target = date(2026, 12, 10)
        early = datetime(2026, 12, 9, 5, 0, tzinfo=ZoneInfo("UTC"))  # 06 UTC run not ready
        runs = get_slot("d1_1100").weather_runs(target, tz=TZ, now=early)
        self.assertEqual(runs[0], (date(2026, 12, 9), "03"))


class BatchOrderTests(unittest.TestCase):
    def test_noon_batch_runs_exaa_slot_last(self):
        from pipeline.operational.config import load_operational_config
        from pipeline.operational.slot_runner import order_slots

        config = load_operational_config(".")
        specs = [get_slot(n) for n in ("d1_1200", "d2_1200", "d3_1200")]
        for now in (
            datetime(2026, 12, 10, 11, 15, tzinfo=ZoneInfo(TZ)),
            datetime(2027, 6, 10, 11, 15, tzinfo=ZoneInfo(TZ)),
        ):
            self.assertEqual([s.name for s in order_slots(config, specs, now)][-1], "d1_1200")


class TargetResolutionTests(unittest.TestCase):
    def test_slots_use_shared_challenges_with_own_target_and_deadline(self):
        from unittest import mock

        from pipeline.operational import slot_runner
        from pipeline.operational.config import load_operational_config
        from pipeline.operational.energy_arena import ArenaChallenge, ArenaTargets

        config = load_operational_config(".")
        berlin = ZoneInfo(TZ)
        challenge_deadline = datetime(2026, 12, 2, 12, 0, tzinfo=berlin)

        def fake_resolve(**kwargs):
            def challenge(cid):
                return ArenaChallenge(
                    cid, datetime.combine(kwargs["requested_target_date"], time(0), berlin),
                    challenge_deadline, "point", "DE_LU", TZ, (0.5,), 2, {},
                )
            return ArenaTargets(challenge(kwargs["point_challenge_id"]),
                                challenge(kwargs["quantile_challenge_id"]))

        now = datetime(2026, 12, 2, 6, 30, tzinfo=berlin)
        with mock.patch.object(slot_runner, "resolve_targets", side_effect=fake_resolve) as resolve:
            d3 = slot_runner.resolve_slot_targets(config, get_slot("d3_1200"), target_date=None, submit=True, now=now)
            d1 = slot_runner.resolve_slot_targets(config, get_slot("d1_0700"), target_date=None, submit=True, now=now)
        self.assertEqual(resolve.call_args_list[0].kwargs["point_challenge_id"], config.arena_point_challenge_id)
        self.assertEqual(d3.target_date, date(2026, 12, 5))
        self.assertEqual(d3.point.deadline, challenge_deadline)
        self.assertEqual(d1.target_date, date(2026, 12, 3))
        self.assertEqual(d1.point.deadline, datetime(2026, 12, 2, 7, 0, tzinfo=berlin))


class StartAtTests(unittest.TestCase):
    """A Pacific-time VM fires at 21:30 local; --start-at 06:30 waits in Berlin time."""

    def _waited(self, now):
        from unittest import mock

        from pipeline.operational import slot_runner

        with mock.patch.object(slot_runner.time_module, "sleep") as sleep:
            seconds = slot_runner.wait_until_local_start(time(6, 30), TZ, now=now)
        return seconds, sleep.call_count

    def test_normal_offset_starts_immediately(self):
        pacific = ZoneInfo("America/Los_Angeles")
        now = datetime(2026, 12, 1, 21, 30, tzinfo=pacific)  # = 06:30 Berlin
        self.assertEqual(self._waited(now), (0.0, 0))

    def test_us_dst_weeks_wait_one_hour(self):
        pacific = ZoneInfo("America/Los_Angeles")
        now = datetime(2027, 3, 20, 21, 30, tzinfo=pacific)  # = 05:30 Berlin
        self.assertEqual(self._waited(now), (3600.0, 1))

    def test_late_start_runs_and_absurd_wait_fails(self):
        from pipeline.operational import slot_runner

        late = datetime(2026, 12, 2, 6, 45, tzinfo=ZoneInfo(TZ))
        self.assertEqual(self._waited(late), (0.0, 0))
        with self.assertRaises(RuntimeError):
            slot_runner.wait_until_local_start(time(6, 30), TZ, now=datetime(2026, 12, 2, 1, 0, tzinfo=ZoneInfo(TZ)))


class WeekAheadLoadTests(unittest.TestCase):
    def test_cache_refetches_only_missing_days(self):
        from pipeline.operational.week_ahead_load import load_week_ahead

        calls = []

        def fetcher(first, last, *, api_key, timezone):
            calls.append((first, last))
            days = pd.date_range(first, min(last, date(2026, 12, 6)), freq="D", tz=timezone)
            return pd.DataFrame({"load_wa_max": 70000.0, "load_wa_min": 45000.0}, index=days)

        with tempfile.TemporaryDirectory() as tmp:
            frame = load_week_ahead(Path(tmp), date(2026, 12, 1), date(2026, 12, 8),
                                    api_key="", timezone=TZ, fetcher=fetcher)
            self.assertEqual(int(frame["load_wa_max"].notna().sum()), 6)  # 8 days, 2 unpublished
            load_week_ahead(Path(tmp), date(2026, 12, 1), date(2026, 12, 8),
                            api_key="", timezone=TZ, fetcher=fetcher)
            self.assertEqual(calls[-1], (date(2026, 12, 7), date(2026, 12, 8)))

    def test_week_ahead_block_and_d7_substitute(self):
        first, target = date(2026, 1, 1), date(2026, 1, 30)
        index = pd.date_range(first, target, freq="D", tz=TZ)
        weather = pd.DataFrame({"wind_speed_cluster_0_h00": 1.0}, index=index)
        load = pd.DataFrame({"load_wa_max": np.arange(30.0) + 100, "load_wa_min": np.arange(30.0)}, index=index)
        load.iloc[-1] = np.nan  # target week not released yet
        X, _ = build_slot_matrices(
            get_slot("d2_1200"), prices=_prices(first, 30), exaa=None, load=load, weather=weather,
            first_feature_date=date(2026, 1, 12), target_date=target, timezone=TZ,
        )
        self.assertIn("load_wa_max_d0", X.columns)
        self.assertFalse(any(c.startswith("load_d0") for c in X.columns))
        note = fill_missing_target_load(X, target)
        self.assertIn("2026-01-23", note)
        self.assertEqual(X["load_wa_max_d0"].iloc[-1], 122.0)


class OptionalLoadTests(unittest.TestCase):
    def test_unpublished_target_day_keeps_cached_history(self):
        from market_cache import load_or_fetch_frame
        from pipeline.operational.slot_runner import _tolerate_unpublished

        class NoMatchingDataError(Exception):
            pass

        def unpublished(start, end):
            raise NoMatchingDataError()

        first, target = date(2026, 11, 25), date(2026, 12, 3)
        index = pd.date_range(pd.Timestamp(first, tz=TZ), pd.Timestamp(target, tz=TZ), freq="15min", inclusive="left")
        history = pd.DataFrame({"load_forecast": np.arange(len(index), dtype=float)}, index=index)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "load_forecast.csv"
            history.to_csv(path)
            with self.assertRaises(NoMatchingDataError):
                load_or_fetch_frame(path, pd.Timestamp(first, tz=TZ), pd.Timestamp(target, tz=TZ),
                                    unpublished, timezone=TZ, allow_incomplete=True)
            frame = load_or_fetch_frame(
                path, pd.Timestamp(first, tz=TZ), pd.Timestamp(target, tz=TZ),
                _tolerate_unpublished(unpublished, "load"), timezone=TZ, allow_incomplete=True,
            )
        self.assertEqual(len(frame), len(index) + 96)
        np.testing.assert_array_equal(frame["load_forecast"].iloc[: len(index)], history["load_forecast"])
        self.assertTrue(frame["load_forecast"].iloc[len(index):].isna().all())


class SlotFeatureTests(unittest.TestCase):
    def test_role_lags(self):
        self.assertEqual(price_lags(1), {"price_d1": 1, "price_d2": 2, "price_d7": 7})
        self.assertEqual(price_lags(3), {"price_d1": 3, "price_d2": 4, "price_d7": 7})

    def test_price_block_uses_only_known_days(self):
        first = date(2026, 1, 1)
        prices = _prices(first, 40)
        index = pd.date_range(date(2026, 1, 15), date(2026, 1, 30), freq="D", tz=TZ)
        for h in (1, 2, 3):
            block = build_price_block(prices, None, index, h, use_exaa=False)
            for i, day in enumerate(index):
                k = (day.date() - first).days
                self.assertAlmostEqual(block[f"price_d1_mtu_10"].iloc[i] / 100, k - h, delta=0.05)
                self.assertAlmostEqual(block[f"price_d2_mtu_10"].iloc[i] / 100, k - h - 1, delta=0.05)
                self.assertAlmostEqual(block[f"price_d7_mtu_10"].iloc[i] / 100, k - 7, delta=0.05)
                # mean of days k-h-6 .. k-h
                self.assertAlmostEqual(
                    block[SEVEN_DAY_AVERAGE_PRICE_COLUMN].iloc[i] / 100, k - h - 3, delta=0.05
                )

    def test_target_row_is_invariant_to_unknown_prices(self):
        first, target = date(2026, 1, 1), date(2026, 1, 30)
        weather = pd.DataFrame(
            {"wind_speed_cluster_0_h00": 1.0},
            index=pd.date_range(first, target, freq="D", tz=TZ),
        )
        for name in ("d3_1200", "d2_1200", "d1_0700"):
            spec = get_slot(name)
            prices = _prices(first, 30)
            kwargs = dict(
                exaa=None, load=None, weather=weather, first_feature_date=date(2026, 1, 12),
                target_date=target, timezone=TZ,
            )
            spec_noload = SlotSpec(name, name, spec.horizon_days, spec.deadline, use_exaa=False,
                                   load_mode="none", weather_model=spec.weather_model)
            X, Y = build_slot_matrices(spec_noload, prices=prices, **kwargs)
            changed = prices.copy()
            last_known = pd.Timestamp(target - timedelta(days=spec.horizon_days), tz=TZ)
            changed.loc[changed.index >= last_known + pd.DateOffset(days=1), "price_da"] += 1000
            X2, Y2 = build_slot_matrices(spec_noload, prices=changed, **kwargs)
            pd.testing.assert_series_equal(X.iloc[-1], X2.iloc[-1])
            self.assertTrue(Y.loc[Y.index > last_known].isna().all().all())
            self.assertTrue(np.isfinite(Y.loc[last_known]).all())

    def test_missing_target_load_uses_d7(self):
        index = pd.date_range("2026-01-01", periods=10, freq="D", tz=TZ)
        X = pd.DataFrame({f"load_d0_mtu{m:02d}": np.arange(10.0) for m in range(2)}, index=index)
        X = X.rename(columns=lambda c: c.replace("mtu", "mtu_"))
        self.assertIsNone(fill_missing_target_load(X, date(2026, 1, 10)))
        X.iloc[-1] = np.nan
        note = fill_missing_target_load(X, date(2026, 1, 10))
        self.assertIn("2026-01-03", note)
        self.assertTrue((X.iloc[-1] == 2.0).all())


class HorizonModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.Y = _matrices(45)
        cls.days = [pd.Timestamp(i).date() for i in cls.X.index]
        cls.pretrained = pretrain_state(cls.X.iloc[:28], cls.Y.iloc[:28], CONFIG)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def _store(self, name):
        store = ModelStore(Path(self._tmp.name) / name)
        store.save_pretrained(self.pretrained)
        return store

    def test_d2_and_d3_members_stop_at_last_known_day(self):
        target = self.days[40]
        for slot, h in (("d2_1200", 2), ("d3_1200", 3)):
            for member, module in slot_members(slot):
                store = self._store(f"{slot}_{member}")
                state, _ = module.advance_state(store, self.X, self.Y, target, CONFIG)
                expected = self.pretrained.covers_through if member == "pretrained_only" else target - timedelta(days=h)
                self.assertEqual(state.covers_through, expected, (slot, member))
                forecast, info = module.forecast_state(state, self.X, self.Y, target, CONFIG)
                self.assertEqual(len(forecast), 96)
                self.assertTrue(np.isfinite(forecast["y_pred"]).all())

    def test_state_beyond_known_prices_is_rejected(self):
        store = self._store("r")
        _, module = slot_members("d1_0700")[1]
        state, _ = module.advance_state(store, self.X, self.Y, self.days[40], CONFIG)
        with self.assertRaises(ValueError):
            forecast_state(state, self.X, self.Y, self.days[40], CONFIG, horizon_days=2)


class IconEuTests(unittest.TestCase):
    def test_needed_leads_bracket_the_delivery_day(self):
        # 06 UTC 2026-12-01 -> delivery 2026-12-04 (CET): 65..89 h, 3-hourly after 78
        leads = needed_leads(date(2026, 12, 1), "06", date(2026, 12, 4), TZ)
        self.assertEqual(leads[0], 65)
        self.assertEqual(leads[-1], 90)
        self.assertIn(78, leads)
        self.assertIn(81, leads)
        with self.assertRaises(ValueError):
            needed_leads(date(2026, 12, 1), "06", date(2026, 12, 7), TZ)

    def test_quarter_hour_flux_conserves_interval_energy(self):
        run = pd.Timestamp("2026-06-01 00:00", tz="UTC")
        valid = pd.DatetimeIndex([run + pd.Timedelta(hours=h) for h in (9, 10, 13)])
        interval_means = np.array([[300.0], [450.0]])  # W/m^2 over 9-10 h and 10-13 h
        seconds = np.array([9, 10, 13]) * 3600.0
        energy = np.concatenate([[[300.0 * 9 * 3600]], [[300.0 * 9 * 3600 + 300.0 * 3600]],
                                 [[300.0 * 9 * 3600 + 300.0 * 3600 + 450.0 * 3 * 3600]]])
        mean_since_start = energy / seconds[:, None]
        frame = _quarter_hour_flux(valid, mean_since_start, run, np.array([[51.0, 10.0]]))
        self.assertEqual(len(frame), 16)
        self.assertAlmostEqual(frame.iloc[:4, 0].mean(), interval_means[0, 0], places=6)
        self.assertAlmostEqual(frame.iloc[4:, 0].mean(), interval_means[1, 0], places=6)

    def test_cos_zenith(self):
        noon = pd.DatetimeIndex([pd.Timestamp("2026-06-21 11:20", tz="UTC")])
        night = pd.DatetimeIndex([pd.Timestamp("2026-06-21 23:00", tz="UTC")])
        # solar elevation at 51 N on 21 June: 90 - 51 + 23.44 = 62.44 deg
        self.assertAlmostEqual(cos_zenith(noon, 51.0, 10.0)[0], np.sin(np.deg2rad(62.44)), places=2)
        self.assertEqual(cos_zenith(night, 51.0, 10.0)[0], 0.0)


if __name__ == "__main__":
    unittest.main()
