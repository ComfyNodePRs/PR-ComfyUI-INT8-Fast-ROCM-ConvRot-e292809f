# MiniMax H3 INT8 Fast for AMD ROCm

DBJ's validated MiniMax H3 loader for the official prequantized INT8 ConvRot FL2VA and Ref2VA diffusion models on AMD ROCm.

[![ComfyUI Registry](https://img.shields.io/badge/ComfyUI_Registry-install-blue)](https://registry.comfy.org/nodes/minimax-h3-int8-fast-rocm)

```bash
comfy node install minimax-h3-int8-fast-rocm
```

## What this release does

`MiniMaxH3INT8FastLoader` uses ComfyUI's native MiniMax H3 model loading so the model's BF16, FP16, and FP32 precision-sensitive conditioning, AdaLN, patch, audio, and video output layers remain intact. Only the checkpoint's intended INT8 ConvRot transformer projections use the scoped ROCm fast path.

Validated models:

- [MiniMax H3 FL2VA INT8 ConvRot](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/MiniMax_H3_FL2VA_pruned_int8_convrot.safetensors)
- [MiniMax H3 Ref2VA INT8 ConvRot](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors)

Validated environment: Linux, ComfyUI 0.32.0, comfy-kitchen 0.2.31, and RX 7900 XTX/gfx1100. Other GPUs and ComfyUI versions are unvalidated.

## LoRA

For a quantized H3 base, place ComfyUI's `LoraLoaderBypassModelOnly` immediately after this loader. ComfyUI-format H3 LoRAs add their residual without rewriting the INT8 base weights.

```text
MiniMaxH3INT8FastLoader
  → LoraLoaderBypassModelOnly (optional)
  → ModelAttentionBackend (comfy kitchen attention)
  → MiniMaxH3FastPatch (optional)
  → MiniMaxH3BlockCacheT8 (optional)
  → MiniMaxH3SigmaShift
  → scheduler / guider / sampler
```

Upstream Turbo LoRAs: [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo/tree/main). Match FL2V LoRAs with FL2VA and Ref2V LoRAs with Ref2VA, and use the LoRA's stated 4-step or 8-step schedule rather than this release's standard 20-step validation schedule.

## Companion packages

- [MiniMax H3 Sol-Attn for AMD ROCm](https://registry.comfy.org/nodes/minimax-h3-sol-attn-rocm)
- [MiniMax H3 Block Cache](https://registry.comfy.org/nodes/minimax-h3-block-cache)

Both accelerators are approximate and opt-in. The INT8 loader is the quality baseline.

## Provenance

This release is derived from [patientx/ComfyUI-INT8-Fast-ROCM](https://github.com/patientx/ComfyUI-INT8-Fast-ROCM), pinned at `f8cff25e7fb1c5f873ccf46bacb06698a89d774e`. See [`H3_COMMUNITY_R01.md`](H3_COMMUNITY_R01.md) for the frozen release details.
