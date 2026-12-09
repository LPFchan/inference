"""Dependency-free contract and patch guards for the dense opt-in."""
import ast
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docker/mangchi-vllm"))
from thor_nvfp4.dense_contract import LOGICAL_WIDTHS, SHAPES, select_tile_n, use_cutlass, validate_alpha_layout
from thor_nvfp4.install import patch_dense_vllm


class DenseContractTests(unittest.TestCase):
    def test_hybrid_requires_uniform_alpha_and_large_m(self):
        for m in (1, 1567, 1568, 262144):
            self.assertEqual(use_cutlass(m, 34816, 5120, True), m >= 1568)
            self.assertFalse(use_cutlass(m, 34816, 5120, False))
        with self.assertRaises(ValueError):
            use_cutlass(2048, 96, 5120, True)

    def test_alpha_boundaries_cover_both_reachable_tiles(self):
        for (n, k), widths in LOGICAL_WIDTHS.items():
            self.assertEqual(validate_alpha_layout(n, k, widths), n != 96)
        with self.assertRaisesRegex(ValueError, "layout"):
            validate_alpha_layout(34816, 5120, (17344, 17472))

    def test_vllm_patches_fail_closed_and_idempotent(self):
        fixtures = {
            "linear": "def init(use_a16=False):\n    config = NvFp4LinearLayerConfig()\n",
            "ct": "class C:\n    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:\n        # Rename CT checkpoint names\n        pass\n",
            "modelopt": "class C:\n    def process_weights_after_loading(self, layer) -> None:\n        self.fmt.pre_process(layer)\n",
        }
        for name, text in fixtures.items():
            patched = patch_dense_vllm(name, text)
            ast.parse(patched)
            self.assertEqual(patched, patch_dense_vllm(name, patched))
            with self.assertRaises(ValueError):
                patch_dense_vllm(name, "changed")

    def test_two_variant_dispatch_boundaries_and_small_output(self):
        for n, k in SHAPES:
            for m in (1, 511, 512, 262144):
                expected = 256 if (n, k) == (5120, 6144) or (m >= 512 and n != 96) else 128
                self.assertEqual(select_tile_n(m, n, k), expected)
        with self.assertRaises(ValueError):
            select_tile_n(262145, 5120, 6144)


if __name__ == "__main__":
    unittest.main()
