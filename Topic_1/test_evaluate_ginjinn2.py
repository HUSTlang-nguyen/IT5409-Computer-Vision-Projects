import unittest

import cv2 as cv
import numpy as np

from count_rice import detect, split_component

from evaluate_ginjinn2 import select_sample


class SampleTest(unittest.TestCase):
    def test_groups_and_reference_counts(self):
        images = [{"id": i, "file_name": f"{i}.jpg"} for i in range(1, 26)]
        boxes = [
            {"id": (i, j), "image_id": i, "category_id": 1, "bbox": [0, 0, 1, 1]}
            for i in range(1, 25)
            for j in range(i)
        ]
        boxes.append({"id": "crowd", "image_id": 1, "iscrowd": 1})
        dataset = {"images": images, "categories": [{"id": 1}], "annotations": boxes}

        rows = select_sample(dataset)
        self.assertEqual(rows, select_sample(dataset | {"images": images[::-1], "annotations": boxes[::-1]}))
        self.assertEqual(len(rows), 24)
        for index, (group, image_id, filename, reference) in enumerate(rows):
            self.assertEqual(group, ("low", "medium", "high")[index // 8])
            self.assertEqual(image_id, reference)
            self.assertEqual(filename, f"{image_id}.jpg")
            self.assertEqual((image_id - 1) // 8, index // 8)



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
