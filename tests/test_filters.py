import unittest

import numpy as np

from somnopy_actigraphy.filters import FilterFamily, IIRFilterSpec


class FilterDesignTests(unittest.TestCase):
    def _spec(self, family: FilterFamily) -> IIRFilterSpec:
        return IIRFilterSpec(family, 1 / 30, 1 / 1_000, 1 / 700, 3.0, 20.0)

    def test_all_filter_families_produce_finite_sos_and_output(self):
        signal = np.sin(np.linspace(0, 8 * np.pi, 500))
        for family in FilterFamily:
            with self.subTest(family=family):
                spec = self._spec(family)
                self.assertTrue(np.isfinite(spec.sos).all())
                self.assertFalse(spec.sos.flags.writeable)
                filtered = spec.apply_offline(signal)
                self.assertEqual(filtered.shape, signal.shape)
                self.assertTrue(np.isfinite(filtered).all())

    def test_frequency_response_uses_physical_hertz(self):
        spec = self._spec(FilterFamily.ELLIPTIC)
        frequency, magnitude = spec.frequency_response(points=128)
        self.assertEqual(len(frequency), 128)
        self.assertGreaterEqual(frequency.min(), 0)
        self.assertLess(frequency.max(), spec.sample_rate_hz / 2)
        self.assertGreater(magnitude[0], magnitude[-1])

    def test_frequency_response_requires_an_integer_point_count(self):
        spec = self._spec(FilterFamily.ELLIPTIC)
        for points in (True, 16.5):
            with self.subTest(points=points), self.assertRaisesRegex(ValueError, "integer"):
                spec.frequency_response(points)  # type: ignore[arg-type]

    def test_causal_filter_state_matches_single_pass(self):
        spec = self._spec(FilterFamily.BUTTERWORTH)
        signal = np.sin(np.linspace(0, 20, 400))
        complete, _ = spec.apply_causal(signal)
        first, state = spec.apply_causal(signal[:173])
        second, _ = spec.apply_causal(signal[173:], state)
        np.testing.assert_allclose(np.r_[first, second], complete)

    def test_rejects_invalid_frequency_order(self):
        with self.assertRaisesRegex(ValueError, "passband < stopband"):
            IIRFilterSpec(FilterFamily.ELLIPTIC, 1.0, 0.3, 0.2, 1.0, 20.0)

    def test_exposed_coefficients_cannot_mutate_cached_design(self):
        spec = self._spec(FilterFamily.ELLIPTIC)
        signal = np.sin(np.linspace(0, 8 * np.pi, 500))
        baseline = spec.apply_offline(signal)
        exposed = spec.sos
        exposed.setflags(write=True)
        exposed[0, 0] = 1_000
        np.testing.assert_array_equal(spec.apply_offline(signal), baseline)

    def test_non_finite_filter_design_is_rejected(self):
        nyquist = (1 / 30) / 2
        spec = IIRFilterSpec(
            FilterFamily.BUTTERWORTH,
            1 / 30,
            0.4 * nyquist,
            0.4 * nyquist + nyquist / 200,
            0.1,
            50.1,
        )
        with self.assertRaisesRegex(ValueError, "filter design"):
            _ = spec.sos

    def test_non_finite_filter_output_is_rejected(self):
        spec = self._spec(FilterFamily.BUTTERWORTH)
        activity = np.full(500, np.finfo(float).max)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            spec.apply_offline(activity)


if __name__ == "__main__":
    unittest.main()
