import json
import logging
from types import SimpleNamespace

import torch
import folder_paths
import comfy.sd
import comfy.quant_ops as quant_ops
from safetensors import safe_open


_BACKEND_NAME = "h3_int8_fast"
_BACKEND_PRIORITY = [_BACKEND_NAME, "hip", "cuda", "triton", "eager"]
_H3_INT8_SHAPES = {
    (5376, 7168),
    (21504, 5376),
    (28672, 5376),
    (5376, 14336),
}
_REQUIRED_KEYS = (
    "blocks.0.attn.qkv_proj.weight",
    "blocks.0.attn.qkv_proj.weight_scale",
    "blocks.0.attn.qkv_proj.comfy_quant",
    "final_layer.audio_out.weight",
    "final_layer.video_out.weight",
)


def _decode_quant_config(tensor):
    return json.loads(bytes(tensor.tolist()).decode("utf-8"))


def validate_h3_int8_checkpoint(path):
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        keys = set(checkpoint.keys())
        missing = [key for key in _REQUIRED_KEYS if key not in keys]
        if missing:
            raise ValueError(f"Not a MiniMax H3 INT8 checkpoint; missing {', '.join(missing)}")

        weight = checkpoint.get_slice("blocks.0.attn.qkv_proj.weight")
        if weight.get_dtype() != "I8":
            raise ValueError("MiniMax H3 fast loading requires prequantized INT8 diffusion weights")

        config = _decode_quant_config(checkpoint.get_tensor("blocks.0.attn.qkv_proj.comfy_quant"))
        if config.get("format") != "int8_tensorwise" or not config.get("convrot"):
            raise ValueError("MiniMax H3 fast loading requires int8_tensorwise ConvRot weights")

        for key in ("final_layer.audio_out.weight", "final_layer.video_out.weight"):
            if checkpoint.get_slice(key).get_dtype() != "F32":
                raise ValueError(f"MiniMax H3 quality boundary requires FP32 {key}")

    return config


def _is_h3_int8_linear(weight, convrot, convrot_groupsize):
    return convrot and convrot_groupsize == 256 and tuple(weight.shape) in _H3_INT8_SHAPES


def enable_h3_int8_backend():
    if torch.version.hip is None or not torch.cuda.is_available():
        raise RuntimeError("MiniMax H3 INT8 Fast requires a ROCm GPU")

    registry = quant_ops.ck.registry
    registry.enable("triton")
    triton_linear = registry.get_implementation("int8_linear", backend="triton")
    fallback_name = "hip" if registry.is_available("hip") else "eager"
    fallback_linear = registry.get_implementation("int8_linear", backend=fallback_name)

    def int8_linear(x, weight, weight_scale, bias=None, out_dtype=torch.bfloat16,
                    convrot=False, convrot_groupsize=256, input_act=None):
        implementation = triton_linear if _is_h3_int8_linear(
            weight, convrot, convrot_groupsize
        ) else fallback_linear
        return implementation(
            x, weight, weight_scale, bias, out_dtype,
            convrot, convrot_groupsize, input_act,
        )

    constraints = registry.get_constraints("triton", "int8_linear")
    registry.register(
        _BACKEND_NAME,
        SimpleNamespace(int8_linear=int8_linear),
        {"int8_linear": constraints},
    )
    registry.set_priority(_BACKEND_PRIORITY)
    logging.info(
        "MiniMax H3 INT8 Fast: using the ROCm Triton backend for int8_linear only; "
        "HIP remains preferred for all other supported operations."
    )


class MiniMaxH3INT8FastLoader:
    @classmethod
    def INPUT_TYPES(cls):
        models = folder_paths.get_filename_list("diffusion_models")
        h3_models = [
            name for name in models
            if "minimax_h3" in name.lower() and "int8" in name.lower() and "convrot" in name.lower()
        ]
        return {"required": {"unet_name": (h3_models,)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_unet"
    CATEGORY = "loaders"
    DESCRIPTION = (
        "Load a prequantized MiniMax H3 INT8 ConvRot diffusion model with native "
        "mixed-precision boundaries and an INT8-only ROCm Triton backend."
    )

    def load_unet(self, unet_name):
        path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        validate_h3_int8_checkpoint(path)
        enable_h3_int8_backend()
        return (comfy.sd.load_diffusion_model(path, model_options={}),)
