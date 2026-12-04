"""DWD open data v1 (icosahedral grid): URLs, steps, cluster means, fluxes."""

from __future__ import annotations

import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.operational import dwd_v1


class DwdV1Tests(unittest.TestCase):
    def test_urls_and_step_names(self):
        url = dwd_v1.step_dir_url("icon-d2", "U_10M", date(2026, 12, 4), "03")
        self.assertTrue(url.endswith("/icon-d2/p/U_10M/r/2026-12-04T03%3A00/s/"))
        self.assertEqual(dwd_v1.step_name(0), "PT000H00M.grib2")
        self.assertEqual(dwd_v1.step_name(20 * 60 + 15), "PT020H15M.grib2")

    def test_icon_d2_needed_steps_cover_the_delivery_day(self):
        # Delivery 2026-12-05 (CET) = 2026-12-04 23:00 .. 2026-12-05 23:00 UTC.
        steps = dwd_v1.icon_d2_needed_steps(date(2026, 12, 4), "03", date(2026, 12, 5), "Europe/Berlin")
        self.assertEqual(steps["u10"], list(range(20 * 60, 44 * 60, 60)))
        self.assertEqual(steps["ASWDIR_S"], list(range(20 * 60, 44 * 60 + 1, 15)))
        self.assertEqual(len(steps["ASWDIR_S"]), 97)
        with self.assertRaises(ValueError):
            dwd_v1.icon_d2_needed_steps(date(2026, 12, 3), "00", date(2026, 12, 5), "Europe/Berlin")

    def test_interval_flux_recovers_constant_fluxes(self):
        origin = pd.Timestamp("2026-12-04 03:00", tz="UTC")
        index = origin + pd.to_timedelta([60, 75, 90, 105], unit="min")
        true_flux = np.array([0.0, 100.0, 40.0])  # per quarter-hour after +60 min
        energy = np.concatenate([[50.0 * 3600], 50.0 * 3600 + np.cumsum(true_flux * 900)])
        seconds = np.array([3600, 4500, 5400, 6300], dtype=float)
        frame = pd.DataFrame({"cluster_0": energy / seconds}, index=index)
        flux = dwd_v1.interval_flux(frame, origin)
        np.testing.assert_allclose(flux["cluster_0"].to_numpy(), true_flux, atol=1e-9)
        self.assertEqual(list(flux.index), list(index[1:]))

    def test_cluster_map_takes_nearest_cell_per_point(self):
        cells_lat = np.array([50.0, 50.0, 52.0])
        cells_lon = np.array([8.0, 10.0, 9.0])
        points = pd.DataFrame(
            {
                "lat": [50.01, 49.99, 50.0, 51.99],
                "lon": [8.01, 10.0, 9.99, 9.0],
                "cluster_id": [0, 1, 1, 1],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clusters.parquet"
            points.to_parquet(path)
            mapping = dwd_v1.build_cluster_map(cells_lat, cells_lon, path, max_km=5.0)
            np.testing.assert_array_equal(mapping.cells, [0, 1, 1, 2])
            # cluster 1 = mean over its points: (20 + 20 + 30) / 3
            np.testing.assert_allclose(mapping.means(np.array([10.0, 20.0, 30.0])), [10.0, 70.0 / 3])
            np.testing.assert_allclose(mapping.means(np.array([10.0, np.nan, 30.0])), [10.0, 30.0])
            with self.assertRaises(ValueError):
                dwd_v1.build_cluster_map(cells_lat[:1], cells_lon[:1], path, max_km=5.0)


if __name__ == "__main__":
    unittest.main()
