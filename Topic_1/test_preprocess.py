import unittest

import numpy as np

from count_rice import detect
from evaluate import evaluate_synthetic
from preprocess import preprocess


class PreprocessingTest(unittest.TestCase):
    def test_clean_and_mixed_noise_at_multiple_orientations(self):
        rows = evaluate_synthetic()
        for name, reference, count, matched, raw_iou, enhanced_iou, periodic in rows:
            with self.subTest(name=name):
                self.assertEqual(count, reference)
                self.assertEqual(matched, reference)
                self.assertEqual(periodic, name != "clean")
                self.assertGreater(float(enhanced_iou), 0.70)
                if periodic:
                    self.assertGreater(float(enhanced_iou), float(raw_iou) + 0.5)

    def test_polarity_option_and_preservation_of_image_dimensions(self):
        image = np.zeros((900, 1100), dtype=np.uint8)
        image[340:360, 440:485] = 220
        bright = preprocess(image).enhanced
        dark = preprocess(255 - image, foreground="dark").enhanced
        np.testing.assert_array_equal(bright, dark)
        self.assertEqual(bright.shape, image.shape)
        self.assertEqual(bright.dtype, image.dtype)
        self.assertEqual(detect(image).count, 1)


if __name__ == "__main__":
    unittest.main()
