"""terminal/tools/video/sdcpp_video.py: the check reads the tree, its submodules and the exe."""

import tempfile
import unittest
from pathlib import Path

import sdcpp_video as V


class CheckTests(unittest.TestCase):
    def test_empty_dir_lists_everything(self):
        with tempfile.TemporaryDirectory() as d:
            missing = V.check(Path(d))
            self.assertTrue(any("--clone" in m for m in missing))
            self.assertTrue(any("ggml" in m for m in missing))
            self.assertTrue(any("--build" in m for m in missing))

    def test_complete_tree_is_ready(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for p in (root / "src/CMakeLists.txt", root / "src/ggml/CMakeLists.txt",
                      root / "src/thirdparty/libwebm/CMakeLists.txt", root / "src/thirdparty/libwebp/CMakeLists.txt",
                      V.exe_path(root)):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("x", encoding="utf-8")
            self.assertEqual(V.check(root), [])


if __name__ == "__main__":
    unittest.main()
