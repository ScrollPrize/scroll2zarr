import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import surface_to_obj


def write_vcps(path, height, width):
    v, u = np.indices((height, width), dtype=np.float64)
    xyz = np.stack((u * 8.64, v * 8.64, 1000.0 + 2.0 * np.sin(u / 3.0) + v), axis=-1)
    header = (
        "width: %d\nheight: %d\ndim: 3\nordered: true\n"
        "type: double\nversion: 1\n<>\n" % (width, height)
    ).encode("ascii")
    path.write_bytes(header + xyz.tobytes())


class VcpsSmoothingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.vcps = self.dir / "surface.vcps"
        write_vcps(self.vcps, 10, 20)

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, outname, zsmooth):
        out = self.dir / outname
        argv = [
            "surface_to_obj.py",
            str(self.vcps),
            str(out),
            "--zstep",
            "2",
            "--zsmooth",
            str(zsmooth),
        ]
        with mock.patch.object(sys, "argv", argv):
            surface_to_obj.main()
        self.assertTrue(out.exists(), "no obj file was written")
        return out

    @staticmethod
    def lines(path, prefix):
        return [line for line in path.read_text().splitlines() if line.startswith(prefix)]

    def test_smoothing_does_not_change_triangulation(self):
        unsmoothed = self.run_main("unsmoothed.obj", 0)
        smoothed = self.run_main("smoothed.obj", 6)
        self.assertNotEqual(self.lines(unsmoothed, "v "), self.lines(smoothed, "v "))
        self.assertEqual(self.lines(unsmoothed, "vt "), self.lines(smoothed, "vt "))
        self.assertTrue(self.lines(unsmoothed, "f "))
        self.assertEqual(self.lines(unsmoothed, "f "), self.lines(smoothed, "f "))


class GridDecimationTests(unittest.TestCase):
    def test_smoothing_uses_the_spacing_of_each_axis(self):
        v, u = np.indices((10, 20), dtype=np.float64)
        xyz = np.stack((u, v * 2, np.ones_like(u)), axis=-1)
        indexed = surface_to_obj.addIndexToXyzs(xyz)
        expected = cv2.GaussianBlur(xyz, (0, 0), sigmaX=2.0, sigmaY=1.0)

        result = surface_to_obj.gridDecimate(indexed, 0, 1.0)

        np.testing.assert_allclose(result[:, :, :3], expected)

    def test_sparse_columns_keep_a_nonzero_stride(self):
        v, u = np.indices((10, 20), dtype=np.float64)
        xyz = np.stack((10 * u, v, np.ones_like(u)), axis=-1)
        indexed = surface_to_obj.addIndexToXyzs(xyz)
        result = surface_to_obj.gridDecimate(indexed, 2, 0)
        np.testing.assert_array_equal(result, indexed[::2])


if __name__ == "__main__":
    unittest.main()
