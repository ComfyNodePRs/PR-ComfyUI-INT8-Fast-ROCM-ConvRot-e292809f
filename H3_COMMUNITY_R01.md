# MiniMax H3 INT8 Fast ROCm r01

This release branch adds `MiniMaxH3INT8FastLoader` to the upstream INT8-Fast ROCm node pack.

- Upstream: <https://github.com/patientx/ComfyUI-INT8-Fast-ROCM>
- Pinned base: `f8cff25e7fb1c5f873ccf46bacb06698a89d774e`
- Validated stack: Linux, ComfyUI 0.32.0, comfy-kitchen 0.2.31, RX 7900 XTX/gfx1100
- Loader contract: official prequantized MiniMax H3 INT8 ConvRot diffusion checkpoints, native H3 mixed-precision islands preserved
- Release-kit SHA-256: `855d84f5532484fa2c209c25f593d428cc310700e5d00f88aa0b1d5e9831d78c`

Use this loader before ComfyUI's `ModelAttentionBackend`, the H3 Sol-Attn patch, and H3 Block Cache. FL2VA and Ref2VA were validated. Other GPUs and ComfyUI versions are unvalidated.
