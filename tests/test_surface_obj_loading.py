import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from surface_to_obj import TrglList


class ObjLoadingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def load(self, text):
        path = self.dir / "surface.obj"
        path.write_text(text)
        return TrglList.loadFromObjFile(path)

    def test_faces_without_texture_coordinates(self):
        result = self.load("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
        self.assertIsNotNone(result)
        tlist, xyz, uv = result
        np.testing.assert_array_equal(tlist.trgls, [[0, 1, 2]])
        self.assertEqual(uv.shape, (3, 2))
        self.assertFalse(uv.any())

    def test_faces_with_vertex_normal_indices(self):
        result = self.load("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1//1 2//2 3//3\n")
        self.assertIsNotNone(result)
        tlist, xyz, uv = result
        np.testing.assert_array_equal(tlist.trgls, [[0, 1, 2]])
        self.assertEqual(uv.shape, (3, 2))
        self.assertFalse(uv.any())

    def test_faces_with_texture_coordinates(self):
        result = self.load(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
            "vt 0.25 0.5\nvt 0.75 0.5\nvt 0.25 1.0\n"
            "f 1/1 2/2 3/3\n"
        )
        self.assertIsNotNone(result)
        tlist, xyz, uv = result
        np.testing.assert_array_equal(tlist.trgls, [[0, 1, 2]])
        np.testing.assert_allclose(uv, [[0.25, 0.5], [0.75, 0.5], [0.25, 1.0]])


if __name__ == "__main__":
    unittest.main()
