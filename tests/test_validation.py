import unittest

import numpy as np

from somnopy_actigraphy.validation import binary_vector, finite_float_vector, readonly_copy


class ValidationTests(unittest.TestCase):
    def test_finite_float_vector_converts_numeric_input(self):
        values = finite_float_vector(np.asarray([1, 2, 3], dtype=np.int16), "activity")
        np.testing.assert_array_equal(values, [1.0, 2.0, 3.0])
        self.assertEqual(values.dtype, np.float64)

    def test_finite_float_vector_rejects_invalid_inputs(self):
        cases = (
            (np.asarray([[1.0], [2.0]]), "one-dimensional"),
            (np.asarray([]), "must not be empty"),
            (np.asarray([1.0, np.nan]), "missing or infinite"),
            (np.asarray(["not-a-number"]), "numeric values"),
        )
        for values, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    finite_float_vector(values, "activity")

    def test_binary_vector_validates_before_integer_conversion(self):
        values = binary_vector(np.asarray([0.0, 1.0, 0.0]), "labels")
        np.testing.assert_array_equal(values, [0, 1, 0])
        self.assertEqual(values.dtype, np.int64)
        with self.assertRaisesRegex(ValueError, "only 0 and 1"):
            binary_vector(np.asarray([0.0, 0.5, 1.0]), "labels")

    def test_readonly_copy_is_contiguous_and_does_not_alias_input(self):
        source = np.arange(10, dtype=np.float32)[::2]
        copied = readonly_copy(source, np.dtype(np.float64))
        source[0] = 99
        np.testing.assert_array_equal(copied, [0, 2, 4, 6, 8])
        self.assertEqual(copied.dtype, np.float64)
        self.assertTrue(copied.flags.c_contiguous)
        self.assertFalse(copied.flags.writeable)


if __name__ == "__main__":
    unittest.main()
