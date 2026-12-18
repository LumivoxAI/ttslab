---
name: lumivox-model-porting
description: Port model inference to a lean Lumivox runtime, compare PyTorch, ONNX Runtime and TensorRT for RTX, or validate exported artifacts, GPU portability, quality, latency and resource limits. Not for using an existing adapter, training models or general Docker setup.
---

# Porting inference for Lumivox

## Freeze the control before exporting

- Identify the consumer, supported operations and hardware, latency boundary, quality criteria, memory budget and cancellation contract. Preserve an executable **unmodified** baseline. Pin upstream revisions, weights, vocabulary, preprocessing, precision, seeds, dependencies, driver and device. Check current upstream inference paths, fixes and reported failures before designing a converter.
- Keep research outside the shipped package. Prototype end to end before agreeing the API with the server owner. A successful export is not approval to replace the adapter, publish artifacts or delete the control.
- Profile setup, input preparation, transfers, repeated compute, decoding, synchronization and host output separately. Use wall time through usable output and GPU events for attribution; enqueue time is not latency. Optimize the dominant cost first. Preserve quality settings; test changes to precision, sampling, context or segmentation separately.
- Inventory the whole dependency chain. Leave fast CPU rules or existing ONNX stages alone unless measurements justify conversion. ONNX is an interchange format, not a speed guarantee. Compare viable runtimes on identical inputs. For ONNX Runtime install one CPU or GPU distribution, check actual provider placement, copies and fused operations; GPU builds can run CPU sessions. Bind device buffers and reuse them across steps where safe.

## Choose the checks for the decision

- Replacing a stage or changing shapes, precision or RNG: [semantic parity](references/parity.md). Compare against the original control before interpreting speedups.
- Targeting TensorRT-RTX, custom CUDA or runtime caches: [GPU deployment](references/rtx.md). Separate compiled, load-tested and executed targets.
- Assessing latency, memory, contention or speculative cancellation: [load tests](references/load.md). Measure through usable output, including replacement after interruption.
- Preparing a reproducible build, distribution or cleanup: [release gates](references/release.md). Publication and removal of the baseline require authorization.

For a full port, apply parity and load checks before release, plus GPU checks where relevant.

- Update this workflow when a new port changes a transferable decision or exposes a reusable failure mode. Keep model-specific parameters, study logs and acceptance results in that model's research record.
