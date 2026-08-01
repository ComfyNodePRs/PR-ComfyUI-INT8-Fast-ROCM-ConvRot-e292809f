import importlib
from pathlib import Path
import sys
import types

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "int8_fast_rocm_prequant_tests"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT)]
    sys.modules[PACKAGE] = package

kernel = importlib.import_module(f"{PACKAGE}.int8_fused_kernel")


def _require_rocm():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires a ROCm GPU")


def test_trellis_static_configs_cover_known_shapes_only():
    assert kernel._trellis_convrot_static_config(4096, 4608, 1536) == (128, 128, 32, 4, 4)
    assert kernel._trellis_convrot_static_config(8398, 1536, 8192) == (128, 256, 64, 8, 3)
    assert kernel._trellis_convrot_static_config(2875, 8192, 1536) == (64, 128, 32, 4, 4)
    assert kernel._trellis_convrot_static_config(123, 777, 555) is None


def test_prequantized_int8_linear_matches_dynamic_path():
    _require_rocm()
    m, n, k = 37, 192, 256
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    weight = torch.randint(-128, 128, (n, k), device="cuda", dtype=torch.int8)
    weight_scale = torch.rand(n, 1, device="cuda", dtype=torch.float32) * 0.01
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)

    expected = kernel.triton_int8_linear_per_row(
        x, weight, weight_scale, bias, torch.bfloat16
    )
    x_int8, x_scale = kernel.triton_quantize_rowwise(x)
    actual = kernel.triton_int8_linear_per_row_prequantized(
        x_int8, x_scale, weight, weight_scale, bias, torch.bfloat16
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
