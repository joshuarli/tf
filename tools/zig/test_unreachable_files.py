"""Exercise the source gate with a referenced Metal file and planted neighbors."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class SourceReachability(unittest.TestCase):
    def test_unused_cpp_and_metal_sibling_are_reported(self):
        scanner = Path(__file__).with_name("unreachable_files.py").resolve()
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            sources = root / "zig" / "kernels" / "metal"
            sources.mkdir(parents=True)
            (root / "build.zig").write_text('const sources = @import("zig/kernels/metal/sources.zig");\n')
            (sources / "sources.zig").write_text('pub const used = @embedFile("used.metal");\n')
            (sources / "used.metal").touch()

            def run():
                return subprocess.run([sys.executable, str(scanner)], cwd=root, capture_output=True, text=True)

            clean = run()
            self.assertEqual(clean.returncode, 0, clean.stdout + clean.stderr)
            (sources / "unused.metal").touch()
            (root / "zig" / "unused.cpp").touch()
            dirty = run()
            self.assertEqual(dirty.returncode, 1, dirty.stdout + dirty.stderr)
            self.assertIn("zig/kernels/metal/unused.metal", dirty.stdout)
            self.assertIn("zig/unused.cpp", dirty.stdout)
            self.assertNotIn("\nzig/kernels/metal/used.metal\n", dirty.stdout)


if __name__ == "__main__":
    unittest.main()
