"""Exercise frozen-library boundaries using retained, isolated project fixtures."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import unittest
from uuid import uuid4


CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import video_library


DATA_OUTPUTS = (
    "video_library.csv", "action_to_video.csv", "query_to_video.csv",
    "category_vocabulary.csv", "special_tokens.json",
)
ATTRIBUTE_COLUMNS = (
    "video_id", "category_ids_json", "category_usable", "category_status", "upload_dt",
    "upload_dt_usable", "content_length_seconds", "content_length_usable", "training_record_count",
)
LARGE_VIDEO = "10000000000000001"


def write_rows(path, columns, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def attribute(video, count, **values):
    result = dict(video_id=str(video), category_ids_json="[0]", category_usable="1",
                  category_status="unique_valid", upload_dt="2020-01-01", upload_dt_usable="1",
                  content_length_seconds="1.5", content_length_usable="1", training_record_count=str(count))
    result.update(values)
    return result


class VideoLibraryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifacts = CODE.parents[1] / "tmp" / ("video_library_tests_" + uuid4().hex)
        cls.artifacts.mkdir(parents=True)
        print(f"Retained video library test fixtures: {cls.artifacts}", flush=True)

    def setUp(self):
        self.case_number = 0

    def fixture(self, attributes=None, train=None):
        self.case_number += 1
        folder = self.artifacts / (self._testMethodName + f"_{self.case_number}")
        folder.mkdir()
        train_path, attribute_path, output = folder / "train.csv", folder / "attributes.csv", folder / "output"
        output.mkdir()
        if train is None:
            train = [dict(video_id="10", video_id_normalized="10"),
                     dict(video_id="0002", video_id_normalized="2"),
                     dict(video_id="0", video_id_normalized="0"),
                     dict(video_id="02", video_id_normalized="2"),
                     dict(video_id=LARGE_VIDEO, video_id_normalized=LARGE_VIDEO)]
        if attributes is None:
            # Deliberately unsorted input; missing length/category must not shrink the library.
            attributes = [attribute(10, 1, category_ids_json="[]", category_usable="0",
                                    category_status="no_valid_value"),
                          attribute(LARGE_VIDEO, 1, category_ids_json="[30]"),
                          attribute(0, 1, content_length_seconds="0", content_length_usable="0"),
                          attribute(2, 2, category_ids_json="[2,2,99]", content_length_seconds="2.25")]
        write_rows(train_path, ("video_id", "video_id_normalized"), train)
        write_rows(attribute_path, ATTRIBUTE_COLUMNS, attributes)
        return train_path, attribute_path, output

    def build_fixture(self):
        train_path, attribute_path, output = self.fixture()
        before = {p: p.read_bytes() for p in (train_path, attribute_path)}
        summary = video_library.build(train_path, attribute_path, output, {"records": 5, "videos": 4})
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content, f"source rewritten: {path}")
        return train_path, attribute_path, output, summary

    def frozen_fixture(self):
        train_path, attribute_path, output, summary = self.build_fixture()
        manifest = {
            "frozen": True, "M": summary["M"],
            "data_outputs": [
                {"path": str(output / name),
                 "sha256": hashlib.sha256((output / name).read_bytes()).hexdigest()}
                for name in DATA_OUTPUTS
            ],
        }
        (output / "library_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return output, manifest

    def test_normalize_video_id_keeps_zero_and_large_integer_precision(self):
        for value, expected in ((0, "0"), ("000", "0"), ("0002", "2"),
                                (10**16 + 1, LARGE_VIDEO), (LARGE_VIDEO, LARGE_VIDEO)):
            with self.subTest(value=value):
                self.assertEqual(video_library.normalize_video_id(value), expected)
        for invalid in ("", "-1", "+1", "1.0", "1e16", " 1", 1.5, True, None):
            with self.subTest(invalid=invalid):
                with self.assertRaises((ValueError, TypeError)):
                    video_library.normalize_video_id(invalid)

    def test_category_bits_known_multilabel_unknown_and_unavailable(self):
        bits, reasons = video_library.encode_categories("[30,0,30]")
        self.assertIsInstance(bits, tuple)
        self.assertIsInstance(reasons, tuple)
        self.assertEqual(len(bits), 32)
        self.assertEqual({i for i, value in enumerate(bits) if value}, {0, 30})
        self.assertTrue(all(value in (0, 1) for value in bits))
        mixed, reasons = video_library.encode_categories("[2,99,2]")
        self.assertEqual({i for i, value in enumerate(mixed) if value}, {2, 31})
        self.assertTrue(reasons)
        for text, available in (("[]", True), ("", True), ("broken", True),
                                ("[0,30]", False)):
            with self.subTest(text=text, available=available):
                result, reasons = video_library.encode_categories(text, available=available)
                self.assertEqual(result, (0,) * 31 + (1,))
                self.assertTrue(reasons)

    def test_build_numeric_order_raw_zero_and_source_variants(self):
        _, _, output, summary = self.build_fixture()
        self.assertEqual(summary["M"], 4)
        self.assertEqual(summary["training_records"], 5)
        rows = read_rows(output / "video_library.csv")
        self.assertEqual([r["video_id"] for r in rows], ["0", "2", "10", LARGE_VIDEO])
        self.assertEqual([int(r["action_index"]) for r in rows], [0, 1, 2, 3])
        self.assertEqual([int(r["query_index"]) for r in rows], [1, 2, 3, 4])
        self.assertEqual(sum(int(r["training_record_count"]) for r in rows), 5)
        self.assertEqual(set(json.loads(rows[1]["original_video_id_values_json"])), {"0002", "02"})
        self.assertEqual(rows[0]["content_length_seconds"], "0")
        self.assertEqual(rows[0]["content_length_usable"], "0")
        self.assertEqual(rows[1]["content_length_seconds"], "2.25")
        self.assertEqual({i for i, x in enumerate(json.loads(rows[1]["category_bits_json"])) if x}, {2, 31})
        self.assertEqual(rows[1]["category_unknown"], "1")
        self.assertEqual(json.loads(rows[2]["category_bits_json"]), [0] * 31 + [1])
        self.assertEqual(len(read_rows(output / "action_to_video.csv")), 4)
        queries = read_rows(output / "query_to_video.csv")
        self.assertEqual([int(r["query_index"]) for r in queries], list(range(6)))
        self.assertEqual([r["video_id"] for r in queries[1:5]], ["0", "2", "10", LARGE_VIDEO])
        for special in (queries[0], queries[-1]):
            self.assertEqual(special["video_id"], "")
            self.assertEqual(special["action_index"], "")
        vocabulary = read_rows(output / "category_vocabulary.csv")
        self.assertEqual(len(vocabulary), 32)
        self.assertEqual([r["category_id"] for r in vocabulary[:31]], [str(i) for i in range(31)])
        self.assertEqual([int(r["category_position"]) for r in vocabulary], list(range(32)))

    def test_attribute_members_and_counts_must_match_training(self):
        for label, rows in (
            ("extra_source_video", [attribute(2, 1), attribute(99, 1)]),
            ("missing_training_video", []),
            ("changed_training_count", [attribute(2, 2)]),
            ("duplicate_attribute_key", [attribute(2, 1), attribute("0002", 1)]),
        ):
            with self.subTest(case=label):
                train, attributes_path, output = self.fixture(
                    attributes=rows, train=[dict(video_id="2", video_id_normalized="2")])
                with self.assertRaises(ValueError):
                    video_library.build(train, attributes_path, output)

    def test_outputs_are_byte_deterministic_and_existing_library_cannot_be_replaced(self):
        train, attributes_path, output, _ = self.build_fixture()
        original = {name: (output / name).read_bytes() for name in DATA_OUTPUTS}
        repeated = output.parent / "repeated"
        repeated.mkdir()
        video_library.build(train, attributes_path, repeated, {"records": 5, "videos": 4})
        self.assertEqual(original, {name: (repeated / name).read_bytes() for name in DATA_OUTPUTS})
        subset = output.parent / "later_subset.csv"
        write_rows(subset, ("video_id", "video_id_normalized"),
                   [dict(video_id="2", video_id_normalized="2")])
        subset_attributes = output.parent / "later_subset_attributes.csv"
        write_rows(subset_attributes, ATTRIBUTE_COLUMNS, [attribute(2, 1)])
        with self.assertRaises((ValueError, FileExistsError)):
            video_library.build(subset, subset_attributes, output)
        self.assertEqual(original, {name: (output / name).read_bytes() for name in DATA_OUTPUTS})

    def test_frozen_lookup_round_trip_pad_unknown_and_action_rejection(self):
        output, _ = self.frozen_fixture()
        library = video_library.FrozenVideoLibrary(output)
        for action, video in enumerate(("0", "2", "10", LARGE_VIDEO)):
            self.assertEqual(library.action_index(video), action)
            self.assertEqual(library.video_for_action(action), video)
            self.assertEqual(library.query_index(video), action + 1)
            record = library.query_record(action + 1)
            self.assertEqual(record["video_id"], video)
            self.assertEqual(record["action_index"], action)
        self.assertEqual(library.action_index("000"), 0)
        self.assertEqual(library.query_index("0002"), 2)
        self.assertIsNone(library.action_index("99"))
        self.assertEqual(library.query_index(None), 0)
        self.assertEqual(library.query_index("99"), 5)
        for query in (0, 5):
            record = library.query_record(query)
            self.assertIsNone(record["video_id"])
            self.assertIsNone(record["action_index"])
        self.assertNotEqual(library.query_record(0)["token_type"], library.query_record(5)["token_type"])
        for bad_action in (-1, 4, 5, True, 1.0, "0"):
            with self.subTest(bad_action=bad_action):
                with self.assertRaises((ValueError, TypeError)):
                    library.video_for_action(bad_action)
        self.assertEqual(library.category_bits("2"), video_library.encode_categories("[2,99]")[0])
        self.assertEqual(library.category_bits("99"), (0,) * 31 + (1,))
        self.assertEqual(library.category_bits(None), (0,) * 32)

    def test_loader_rejects_changed_frozen_data(self):
        output, _ = self.frozen_fixture()
        with (output / "action_to_video.csv").open("a", encoding="utf-8") as stream:
            stream.write("99,99,100\n")
        with self.assertRaises(ValueError):
            video_library.FrozenVideoLibrary(output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
