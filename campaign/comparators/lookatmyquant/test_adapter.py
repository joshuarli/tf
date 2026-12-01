import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "bench"), str(HERE)]

import server  # noqa: E402


class ArgvTest(unittest.TestCase):
    def test_serve_stays_on_the_serial_path(self):
        argv = server.argv(Path("/models/split"), 18080, 2, 512)
        self.assertEqual(argv[:2], ["python3", str(server.HEAVY)])
        self.assertEqual(argv[argv.index("--max-batch") + 1], "1")
        self.assertEqual(argv[argv.index("--reasoning-effort") + 1], "high")
        self.assertEqual(argv[argv.index("--context") + 1], "32768")


class MetadataTest(unittest.TestCase):
    def test_split_manifest_and_settings_are_recorded(self):
        with tempfile.TemporaryDirectory() as temp:
            model = Path(temp) / "Model@5e4fec653bd6"
            model.mkdir()
            (model / "split.json").write_text(json.dumps({"format": "inkling2-split-v2"}))
            meta = server.metadata(model)
            self.assertEqual(meta["hashes"]["format"], "inkling2-split-v2")
            self.assertEqual(meta["hashes"]["revision"], "5e4fec653bd6")
            self.assertEqual(meta["hashes"]["split_cache_mb"], server.CACHE_MB)
            self.assertIn("prompt_cache_gib", meta["omitted"])
            self.assertEqual(meta["footprint"], None)

    def test_a_directory_without_split_json_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(SystemExit):
                server.metadata(Path(temp))


if __name__ == "__main__":
    unittest.main()
