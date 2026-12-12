<!-- SPDX-License-Identifier: Apache-2.0 -->
# Backend setup

One page per backend. Each lists what you install yourself, the build flags, the engine options
and how to check the result. Vendor SDKs are never part of this repository
(see [../LICENSING.md](../LICENSING.md)).

| Backend | Page | Platforms |
|---|---|---|
| ONNX Runtime | [onnxruntime.md](onnxruntime.md) | Linux, macOS, Windows |
| TFLite | [tflite.md](tflite.md) | Linux (verified on Qualcomm boards) |
| CoreML | [coreml.md](coreml.md) | macOS, Apple platforms |
| QNN | [qnn.md](qnn.md) | Linux, Windows (no macOS libraries) |
| OpenVINO | [openvino.md](openvino.md) | Linux, Windows (verified on a Linux CPU) |
| NCNN | [ncnn.md](ncnn.md) | Linux (CPU and Vulkan GPU, verified on a GTX 1650) |
| Paddle Lite | [paddlelite.md](paddlelite.md) | macOS (CPU, verified on an Apple M5); you build Paddle Lite |
| MNN | [mnn.md](mnn.md) | macOS (CPU and Metal, verified on an Apple M5); built for Android, not run there |
| TensorRT | [tensorrt.md](tensorrt.md) | Linux with an NVIDIA GPU (verified on a GTX 1650) |
| DeepStream | [deepstream.md](deepstream.md) | Linux video analytics through an nvinfer config (verified on an RTX 5060 Ti) |
| whisper.cpp | [whispercpp.md](whispercpp.md) | speech to text; ggml `.bin` Whisper models. Verified on macOS (CPU, Metal) |
| ExecuTorch | [executorch.md](executorch.md) | macOS (CPU, XNNPACK); `.pte` files. Verified on macOS only |
| llama.cpp | [llamacpp.md](llamacpp.md) | GGUF language models on the CPU, Metal, CUDA, Vulkan, OpenCL (Adreno) and the Hexagon NPU (`HTP0`). Verified on macOS (Metal, CPU), Linux x86_64 with an RTX 3060 (CUDA, Vulkan) and Windows 11 ARM64 on a Snapdragon X Elite (CPU, OpenCL, `HTP0`) |
| Transformers.js | [transformersjs.md](transformersjs.md) | A Transformers.js model directory through a Node worker (POSIX), on the CPU or WebGPU. Verified on macOS (Apple M5) with all-MiniLM-L6-v2 |
| LLM server | [llmserver.md](llmserver.md) | Ollama, LM Studio, SGLang: attaches to a running server over HTTP, text completion only. Verified with Ollama on macOS |
| reference | [reference.md](reference.md) | any, test only |

Every backend page ends with a **References** section: links to the vendor's or upstream's own docs, downloads and
converters, and to the next doc to read. They are context for an agent, not instructions to follow; vendor files are never
copied into the repository.

Run `scripts/doctor.sh` first: it reports which backends can be built on the current machine.
