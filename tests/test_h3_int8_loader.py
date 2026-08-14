import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "int8_fast_rocm_h3_tests"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT)]
    sys.modules[PACKAGE] = package

loader = importlib.import_module(f"{PACKAGE}.h3_int8_loader")
_BACKEND_NAME = loader._BACKEND_NAME
_is_h3_int8_linear = loader._is_h3_int8_linear
enable_h3_int8_backend = loader.enable_h3_int8_backend
validate_h3_int8_checkpoint = loader.validate_h3_int8_checkpoint


def _checkpoint(path, audio_dtype=torch.float32):
    config = torch.tensor(
        list(json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode()),
        dtype=torch.uint8,
    )
    save_file(
        {
            "blocks.0.attn.qkv_proj.weight": torch.zeros((8, 8), dtype=torch.int8),
            "blocks.0.attn.qkv_proj.weight_scale": torch.ones((8, 1), dtype=torch.float32),
            "blocks.0.attn.qkv_proj.comfy_quant": config,
            "final_layer.audio_out.weight": torch.zeros((2, 8), dtype=audio_dtype),
            "final_layer.video_out.weight": torch.zeros((6, 8), dtype=torch.float32),
        },
        str(path),
    )


class H3INT8LoaderTests(unittest.TestCase):
    def test_checkpoint_requires_int8_convrot_and_fp32_output_heads(self):
        with tempfile.TemporaryDirectory() as directory:
            valid = Path(directory) / "valid.safetensors"
            invalid = Path(directory) / "invalid.safetensors"
            _checkpoint(valid)
            _checkpoint(invalid, audio_dtype=torch.bfloat16)

            self.assertEqual(validate_h3_int8_checkpoint(valid)["convrot_groupsize"], 256)
            with self.assertRaisesRegex(ValueError, "FP32 final_layer.audio_out.weight"):
                validate_h3_int8_checkpoint(invalid)

    def test_fast_backend_is_limited_to_h3_convrot_projection_shapes(self):
        h3_weight = torch.empty((21504, 5376), dtype=torch.int8, device="meta")
        other_weight = torch.empty((4096, 4096), dtype=torch.int8, device="meta")

        self.assertTrue(_is_h3_int8_linear(h3_weight, True, 256))
        self.assertFalse(_is_h3_int8_linear(h3_weight, False, 256))
        self.assertFalse(_is_h3_int8_linear(h3_weight, True, 64))
        self.assertFalse(_is_h3_int8_linear(other_weight, True, 256))

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "requires ROCm")
    def test_fast_backend_only_overrides_int8_linear(self):
        import comfy.quant_ops as quant_ops

        registry = quant_ops.ck.registry
        old_priority = list(registry._priority)
        try:
            enable_h3_int8_backend()
            self.assertEqual(registry._capabilities[_BACKEND_NAME], {"int8_linear"})
            self.assertEqual(registry.get_capable_backend("int8_linear"), _BACKEND_NAME)
            self.assertNotEqual(registry.get_capable_backend("adaln"), _BACKEND_NAME)
        finally:
            registry.disable(_BACKEND_NAME)
            registry.set_priority(old_priority)


if __name__ == "__main__":
    unittest.main()
