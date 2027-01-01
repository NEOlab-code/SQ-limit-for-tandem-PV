"""CPU regressions for the one-diode reconstruction's exact FF contract."""
import csv
from pathlib import Path
import unittest

import numpy as np
from scipy.optimize import minimize_scalar
from tandem_sq.reconstruction import (
    ff_from_normalized_voc, reconstruct_jv_curve, solve_nvt_from_voc_ff,
)

ROOT = Path(__file__).resolve().parents[1]

def independent_ff(voc, nvt):
    # Explicitly maximize the normalized power curve with scipy's bounded
    # optimizer, independent of the stationarity inversion.
    v = voc / nvt
    def negative_power(z):
        current = -np.expm1(v * (z - 1.0)) / -np.expm1(-v)
        return -z * current
    optimum = minimize_scalar(negative_power, bounds=(0.0, 1.0),
                              method="bounded", options={"xatol": 1e-14})
    assert optimum.success
    return -optimum.fun

class FillFactorTests(unittest.TestCase):
    def check_reconstruction(self, voc, jsc, ff):
        f = ff / 100 if ff > 1 else ff
        curve = reconstruct_jv_curve(voc, jsc, ff, n_points=10001)
        self.assertAlmostEqual(curve.current_ma_cm2[0], jsc, places=10)
        self.assertAlmostEqual(curve.current_ma_cm2[-1], 0., places=9)
        self.assertAlmostEqual(independent_ff(voc, curve.nvt_v), f, delta=2e-8)
        sampled_ff = max(curve.voltage_v * curve.current_ma_cm2) / (voc*jsc)
        self.assertAlmostEqual(sampled_ff, f, delta=1e-6)

    def test_bundled_experimental_milestones(self):
        with (ROOT / "data" / "experimental_milestones.csv").open() as stream:
            for row in csv.DictReader(stream):
                with self.subTest(case=row["short_label"]):
                    self.check_reconstruction(float(row["voc_v"]), float(row["jsc_ma_cm2"]),
                                              float(row["ff_pct"]))

    def test_low_fill_factor(self):
        self.check_reconstruction(1.0, 20.0, .26)

    def test_high_fill_factor(self):
        self.check_reconstruction(1.0, 20.0, .94)

    def test_percent_and_fraction_consistent(self):
        a = reconstruct_jv_curve(1.7, 12.3, 81.)
        b = reconstruct_jv_curve(1.7, 12.3, .81)
        np.testing.assert_array_equal(a.current_ma_cm2, b.current_ma_cm2)

    def test_normalization_scale(self):
        a = solve_nvt_from_voc_ff(1.0, .8)
        b = solve_nvt_from_voc_ff(2.0, .8)
        self.assertAlmostEqual(b, 2 * a, places=12)

    def test_green_helper_keeps_approximation_semantics(self):
        self.assertAlmostEqual(ff_from_normalized_voc(10), (10-np.log(10.72))/11)

    def test_out_of_range_ff_rejected(self):
        for ff in (.25, .95, 1.0):
            with self.assertRaises(ValueError):
                solve_nvt_from_voc_ff(1.0, ff)

if __name__ == "__main__":
    unittest.main()
