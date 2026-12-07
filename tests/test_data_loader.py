import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src import data_loader as loader


class DatasetSplitTests(unittest.TestCase):
    def test_fresh_split_is_disjoint_stratified_reproducible_and_cached(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            raw.mkdir()
            base_path, extra_path = raw / "base.csv", raw / "extra.csv"
            base = pd.DataFrame([
                {"comment": f"review original product {rating} sample {index}", "label": rating, "split": "test"}
                for rating in range(1, 6) for index in range(40)
            ])
            # Include same-label duplicate, conflicting labels, empty text, invalid rating.
            base = pd.concat([base, base.iloc[[0]], pd.DataFrame([
                {"comment": "conflicting review", "label": 1},
                {"comment": "conflicting review", "label": 5},
                {"comment": " ", "label": 3},
                {"comment": "invalid rating", "label": 9},
            ])], ignore_index=True)
            extra = pd.DataFrame([
                {"content": f"review tgdd product {rating} sample {index}", "stars": rating}
                for rating in range(1, 6) for index in range(40)
            ])
            base.to_csv(base_path, index=False)
            extra.to_csv(extra_path, index=False)
            with patch.multiple(loader, RAW_DIR=raw, BASE_RAW_PATH=base_path,
                                SUPPLEMENT_RAW_PATH=extra_path, PREPARED_DIR=root / "prepared"):
                first = loader.prepare_vietnamese_dataset(segment_words=False)
                self.assertEqual([len(frame) for frame in first], [280, 60, 60])
                combined = pd.concat(first)
                self.assertEqual(len(combined), 400)
                self.assertFalse(combined.clean_text.duplicated().any())
                self.assertNotIn("conflicting review", set(combined.raw_text))
                for left, right in combinations(first, 2):
                    self.assertFalse(set(left.clean_text) & set(right.clean_text))
                    self.assertFalse(set(left.raw_text.map(loader.text_key)) & set(right.raw_text.map(loader.text_key)))
                for frame in first:
                    self.assertEqual(len(frame.groupby(["source", "rating"])), 10)
                # Existing cache must avoid recomputing preprocessing.
                with patch.object(loader, "clean_text", side_effect=AssertionError("cache miss")):
                    cached = loader.prepare_vietnamese_dataset(segment_words=False)
                rebuilt = loader.prepare_vietnamese_dataset(segment_words=False, rebuild=True)
                for a, b, c in zip(first, cached, rebuilt):
                    pd.testing.assert_frame_equal(a, b)
                    pd.testing.assert_frame_equal(a, c)


if __name__ == "__main__":
    unittest.main()
