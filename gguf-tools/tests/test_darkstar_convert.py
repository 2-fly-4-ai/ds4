import importlib.util
from pathlib import Path
import unittest
import numpy as np

path = Path(__file__).resolve().parents[1] / "darkstar_qwen27_convert.py"
spec = importlib.util.spec_from_file_location("darkstar_convert", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PackTests(unittest.TestCase):
    def test_all_codes_and_scales(self):
        # Every finite positive E4M3 scale and all E2M1 code combinations.
        weight = np.tile(np.arange(256, dtype=np.uint8), (126, 1))
        scale = np.repeat(np.arange(1, 127, dtype=np.uint8)[:, None], 32, axis=1)
        packed = module.pack_adjacent(weight, scale).reshape(126, 8, 36)
        np.testing.assert_array_equal(packed[:, :, 32:].reshape(126, 32), scale)
        np.testing.assert_array_equal(packed[:, :, :32].reshape(126, 256), weight)
        codes = np.stack([weight & 15, weight >> 4], axis=-1).reshape(126, 512)
        data = packed[:, :, :32].reshape(126, 256)
        rebuilt = np.empty((126, 512), dtype=np.uint8)
        rebuilt[:, 0::2], rebuilt[:, 1::2] = data & 15, data >> 4
        np.testing.assert_array_equal(codes, rebuilt)

    def test_reject_bad_scales(self):
        for bad in (0, 127, 128, 255):
            with self.assertRaises(ValueError):
                module.pack_adjacent(np.zeros((1, 32), np.uint8), np.full((1, 4), bad, np.uint8))

    def test_reject_bad_layout(self):
        for w, s in [(np.zeros((2, 32), np.uint8), np.ones((1, 4), np.uint8)),
                     (np.zeros((1, 16), np.uint8), np.ones((1, 2), np.uint8)),
                     (np.zeros((1, 32), np.float32), np.ones((1, 4), np.uint8))]:
            with self.assertRaises(ValueError):
                module.pack_adjacent(w, s)


if __name__ == "__main__":
    unittest.main()
