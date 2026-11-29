---
title: Ascend torchtitan backend
description: Feasibility and effort estimate for a torchtitan-ascend backend on Ascend 950DT. Not implemented.
---

This page is a feasibility note, not a runnable guide. Miles currently runs Ascend through the FSDP
path described in [Ascend NPUs](/hardware-platforms/ascend-npu); no torchtitan-ascend backend is in
the tree.

## Conclusion

Adding a torchtitan-ascend backend is a separate project, not a switch of the existing backend.

| Scope | Estimate |
|---|---|
| Single-node Qwen3 0.6B/4B, eager, broadcast, 2–4 cards (MVP) | 5–7 engineer-weeks |
| Upstream-quality backend (TP/PP/EP, tests, docs, CI) | 10–14 engineer-weeks |

It cannot be built on the current torch 2.13 stack: Miles' `torchtitan` extra requires
`torch>=2.14`, and the torchtitan-npu plugin currently targets a torch_npu 2.15 development stack.

## Why the estimate is not smaller

| Area | Issue |
|---|---|
| Toolchain | A new image is needed: torch/torch_npu 2.15, matching triton-ascend, SGLang, and sgl-kernel-npu builds. The validated torch 2.13 image cannot be reused. |
| Attention | On a non-FlexAttention platform, `torchtitan_utils/config.py` replaces inner attention with TPU kernels; NPU needs its own Ascend attention implementation or an eager fallback. |
| Plugin coupling | torchtitan-npu is a monkey-patch plugin. It must stay aligned with Miles' pinned `torchtitan==0.4.0` APIs and model packages. |
| Miles integration | Platform facts, trainer/compile settings, HCCL broadcast weight sync, DCP checkpoints, device RNG, Ray actor environment, and a new launcher all need NPU coverage. |
| Engine | SGLang NPU must serve the same model and torch generation; the existing SGLang build is tied to torch 2.13. |
| Validation | CPU tests, 2/4/8-card end-to-end runs, resumption, and TP/PP/EP combinations; NPU CI is not wired today. |

## Reusable from the FSDP work

- The `Platform` abstraction and NPU facts: `ASCEND_RT_VISIBLE_DEVICES`, `hccl`, `broadcast`,
  no Triton kernels, no FlexAttention.
- The `scripts/npu/` launcher layout, launch-script snapshots, and `docker/Dockerfile.npu`.
- The HCCL process-group and broadcast weight-sync path, plus the container runtime and driver
  mounts.

## Suggested phases

| Phase | Work | Estimate |
|---|---|---|
| P0 | Standalone torchtitan-npu validation on Ascend 950: torch 2.15, FSDP2/EP, Qwen3.8; confirm Qwen3.5 support | 1–2 weeks |
| P1 | New image/toolchain: torch 2.15, CANN, triton-ascend, SGLang, sgl-kernel; baseline Qwen regression | 2–4 weeks |
| P2 | Miles integration: platform facts, Ascend inner attention, trainer/checkpoint/weight sync, launcher | 2–4 weeks |
| P3 | End-to-end and scale: 2/4/8 cards, one rollout, resume, stability | 2–3 weeks |
| P4 | Upstream polish: tests, snapshots, docs, CI/validation matrix | 1–2 weeks |

Inkling 2 Mini is not part of this estimate; it adds model conversion plus SGLang support for its
looped Block Attention Residuals architecture, roughly another 4–8 weeks.

## Decision

Deferred. Keep the FSDP path as the supported Ascend route and start the torchtitan work only after
P0 confirms the torch 2.15 toolchain on Ascend 950.
