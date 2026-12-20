import unittest

import cv2 as cv
import numpy as np

from count_rice import detect, split_component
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


class CountLabelsTest(unittest.TestCase):
    def test_labels_keep_ids_above_uint8_range(self):
        image = np.zeros((720, 720), dtype=np.uint8)
        for y in range(20, 720, 40):
            for x in range(20, 720, 40):
                cv.circle(image, (x, y), 8, 220, -1)

        result = detect(image)
        self.assertEqual(result.count, 324)
        np.testing.assert_array_equal(np.unique(result.labels), np.arange(325))

    def test_split_assigns_bridge_and_keeps_first_core_on_ties(self):
        image = np.zeros((60, 100), dtype=np.uint8)
        cv.circle(image, (25, 30), 12, 1, -1)
        cv.circle(image, (75, 30), 12, 1, -1)
        cv.line(image, (25, 30), (75, 30), 1, 1)

        labels, centers = split_component(image)
        self.assertEqual(len(centers), 2)
        np.testing.assert_array_equal(labels != 0, image != 0)
        self.assertEqual(labels[30, 50], 1)
        self.assertEqual(labels[30, 51], 2)


if __name__ == "__main__":
    unittest.main()
