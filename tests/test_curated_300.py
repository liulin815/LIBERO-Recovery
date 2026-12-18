import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from benchmark_failure import curated_300 as curated


class Curated300Test(unittest.TestCase):
    def test_release(self):
        rows = curated.read_selection()
        self.assertEqual(len({r["scene_id"] for r in rows}), 300)
        self.assertEqual(Counter(r["level"] for r in rows), {f"L{i}": 75 for i in range(1, 5)})
        self.assertEqual(Counter(r["source"] for r in rows), {
            "libero_10": 37, "libero_90": 76, "libero_goal": 47,
            "libero_object": 86, "libero_spatial": 54,
        })
        for row in rows:
            self.assertTrue(curated.task_bddl(row).is_file(), row["scene_id"])

    def test_injected_ids_and_filters(self):
        rows = curated.read_selection("L4", "libero_10")
        self.assertEqual(len(rows), 15)
        for row in rows:
            self.assertTrue(row["scene_id"].startswith("l4_injected__libero_10__"))
            self.assertTrue(Path(row["bddl_file"]).name.startswith("l4i_step_"))
        with self.assertRaises(ValueError):
            curated.read_selection(suite="typo")

    def test_bad_index_does_not_fall_back_to_directory_scan(self):
        rows = curated.read_selection()
        with tempfile.TemporaryDirectory() as tmp:
            index = Path(tmp) / "bad.jsonl"
            with patch.object(curated, "INDEX", index):
                for key, bad in (("level", "L9"), ("scene_id", rows[1]["scene_id"]),
                                 ("bddl_file", "../outside.bddl"), ("sim_state_file", "wrong.npy")):
                    with self.subTest(key=key):
                        records = [{**rows[0], key: bad}, *rows[1:]]
                        index.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
                        with self.assertRaises(ValueError):
                            curated.read_selection()

    def test_download_only_missing_pair_members(self):
        row = curated.read_selection()[0]
        with tempfile.TemporaryDirectory() as tmp, patch.object(curated, "ROOT", Path(tmp)):
            bddl = Path(tmp) / row["bddl_file"]
            state = Path(tmp) / row["sim_state_file"]
            bddl.parent.mkdir(parents=True)
            bddl.write_bytes(b"(define (problem test))")
            with self.assertRaises(FileNotFoundError):
                curated.check_files([row])
            with patch.object(curated, "_fetch", side_effect=lambda p: p.write_bytes(b"\x93NUMPY")) as fetch:
                curated.check_files([row], download=True)
                curated.check_files([row], download=True)
                fetch.assert_called_once_with(state)
            self.assertEqual(bddl.read_bytes(), b"(define (problem test))")


if __name__ == "__main__":
    unittest.main()
