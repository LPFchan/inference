"""CPU numerical tests; run with the candidate image's Torch installation."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docker/mangchi-vllm"))
try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from thor_nvfp4.adapter import plain_parameter, swizzle_scales
    from thor_nvfp4.check import quant_dequant, unpack
    from thor_nvfp4.diagnose import unswizzle_scales
    try:
        import vllm.model_executor.parameter as vllm_parameter
    except ImportError:
        vllm_parameter = None


@unittest.skipIf(torch is None, "Requires Torch; runnable on CPU inside the candidate image")
class ThorReferenceTests(unittest.TestCase):
    @unittest.skipIf(
        torch is None or vllm_parameter is None,
        "Requires the candidate image's vLLM parameter classes",
    )
    def test_plain_parameter_strips_vllm_subclass_without_copying_storage(self):
        with (
            patch.object(vllm_parameter, "get_tensor_model_parallel_rank", return_value=0),
            patch.object(
                vllm_parameter,
                "get_tensor_model_parallel_world_size",
                return_value=1,
            ),
        ):
            source = vllm_parameter.ModelWeightParameter(
                data=torch.arange(24, dtype=torch.uint8).reshape(2, 3, 4),
                input_dim=1,
                output_dim=2,
                weight_loader=lambda *args: None,
            )
        result = plain_parameter(source)
        self.assertIs(type(result), torch.nn.Parameter)
        self.assertEqual(result.data_ptr(), source.data_ptr())

    def test_fp4_midpoints_round_to_even(self):
        values = torch.tensor([[-6, -5, -3.5, -2.5, -1.75, -1.25, -.75, -.25,
                                .25, .75, 1.25, 1.75, 2.5, 3.5, 5, 6]])
        expected = torch.tensor([[-6, -4, -4, -2, -2, -1, -1, 0, 0, 1, 1, 2, 2, 4, 4, 6]])
        result, codes, scales = quant_dequant(values, 1.0, return_fields=True)
        torch.testing.assert_close(result, expected.float(), rtol=0, atol=0)
        self.assertEqual(codes[0, 7].item(), 8)  # negative zero
        packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
        torch.testing.assert_close(unpack(packed, scales.view(torch.float8_e4m3fn), 1.0), result, rtol=0, atol=0)

    def test_per_row_global_scale_matches_scalar_calls(self):
        values = torch.linspace(-3, 3, 64).reshape(2, 32)
        scales = torch.tensor([[.01], [.07]])
        actual = quant_dequant(values, scales)
        expected = torch.cat([quant_dequant(values[i:i + 1], scales[i, 0]) for i in range(2)])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(quant_dequant(torch.zeros(2, 32), scales), torch.zeros(2, 32))

    def test_scale_swizzle_inverse_preserves_every_byte(self):
        raw = torch.arange(256 * 8).remainder(256).to(torch.uint8).reshape(1, 256, 8)
        swizzled = swizzle_scales(raw.view(torch.float8_e4m3fn))
        restored = unswizzle_scales(swizzled[0], 256, 8)
        self.assertTrue(torch.equal(restored, raw[0]))


if __name__ == "__main__":
    unittest.main()
