# ONNX classifier

The fixture of phase 3, section 3 (`MmsmOnnx`): a small classifier in ONNX, and the same graph's weights as `.npy`,
so that the graph written in `.math` and run by the reference executor can be compared with ONNX Runtime.

Generated once, on 12 December 2026, in a throwaway container (`python:3.12-slim`, Python 3.12.16, numpy 2.5.5,
onnx 1.23.2, onnxruntime 1.32.0); the container is gone and the script is not in this repository (the rule "no Python
in the tests" stays). The weights come from `numpy.random.default_rng(20261212)`.

| File | What it is |
|---|---|
| `classifier.onnx` | `y = softmax(relu(x W1 + b1) W2 + b2)`: `Gemm`, `Relu`, `Gemm`, `Softmax` (axis −1), opset 17, IR version 8, `float32`; input `x` `[1, 8]`, output `y` `[1, 4]`, the weights as initializers |
| `w1.npy`, `b1.npy`, `w2.npy`, `b2.npy` | The same weights, `float32`: `[8, 16]`, `[16]`, `[16, 4]`, `[4]` |
| `x.npy` | One input, `float32` `[1, 8]` |
| `y_ort.npy` | What ONNX Runtime gave for `x`, `float32` `[1, 4]`: (0.0828511, 0.6800500, 0.1134487, 0.1236503) |
| `manifest.json` | The sha256 of the files above: the manifest of `where in "onnx/" verified by "manifest.json"` |

The weights in `float64`, through numpy, give `y_ort` within 1e-8.
