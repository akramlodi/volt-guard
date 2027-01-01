# C++ inference service

A small C++20 program that turns a telemetry window into the two gate scores, XGBoost and the INT8 CNN. It exists to compare a native runtime with Python on correctness and speed. Python stays the default.

```
Python                                                     C++ (child process)
replay -> CAN -> engine: 60-sample window --- stdin ---> features -> XGBoost (ONNX) --+
                 rules, state machine, outbox <- stdout -  CNN inputs -> INT8 CNN -----+
```

It only computes scores. Rules, hard limits, states, alerts, the outbox, MQTT and the database stay in Python. It has no network access code and sends nothing to a vehicle.

## Build and run

You need macOS on Apple silicon and the Xcode command line tools. CMake comes from Homebrew:

```sh
brew install cmake
(cd cpp && cmake --workflow --preset release)           # configure, build and run CTest
.venv/bin/python -m voltguard serve --runtime cpp       # the dashboard, with the gate models in C++
.venv/bin/python -m voltguard cpp-parity                # rewrites the parity block below
.venv/bin/python -m voltguard cpp-benchmark             # rewrites the benchmark block below
```

| Dependency | Source |
|---|---|
| CMake 3.28 or newer | Homebrew (`cmake`) |
| ONNX Runtime 1.32.0 | Official release on GitHub, `microsoft/onnxruntime`, `onnxruntime-osx-arm64-1.32.0.tgz`. CMake downloads it into `build/` and checks its SHA-256 |

ONNX Runtime is not taken from Homebrew because Homebrew moves to new versions by itself. The C++ service must use the version that Python uses, or the scores could drift apart. A test compares the two pins.

If the unpacked ONNX Runtime folder is missing or incomplete, running the build command again unpacks it from the downloaded archive.

`cmake --workflow --preset sanitize` builds a second copy with the address and undefined-behaviour sanitizers and runs the same CTest tests.

The trained models must exist (`python -m voltguard train`). With `--runtime cpp` the Isolation Forest, which is advisory, is not run or shown. The `voltguard_inference_latency_seconds` metric then covers the whole request, including feature extraction and the pipe, so do not compare it with the Python runtime's values.

## Design

| File | Contents |
|---|---|
| `cpp/src/features.*` | The 24 features and the 9 CNN input channels |
| `cpp/src/models.*` | One ONNX model, loaded through the ONNX Runtime C++ API |
| `cpp/src/protocol.*` | The frames on stdin and stdout |
| `cpp/src/config.*` | Reads `configs/features.yaml` and `configs/runtime.yaml` |
| `voltguard/cpp_runtime.py` | Starts the service and talks to it |
| `voltguard/cpp_compare.py` | Parity and benchmark |

- **Threads.** `configs/runtime.yaml` sets one intra-op and one inter-op thread. Python and C++ both read it.
- **Same settings.** C++ reads the window length and CNN scales from the same YAML file as Python. Its parser accepts only the plain subset of YAML those files use and refuses anything else.
- **XGBoost through ONNX.** Python rewrites the trained trees as an ONNX tree model (`artifacts/xgboost.onnx`) each time it starts the service, so it cannot be out of date. C++ then needs one library for both models. The parity test compares the result with native XGBoost.
- **Exact features.** Floating-point sums depend on the order of the additions, so C++ adds in the order NumPy does. Automatic fused multiply-add is switched off and used only where NumPy uses it. The one known difference is the "standard deviation of the cells" CNN channel: NumPy adds partly sorted values and C++ fully sorted ones, which changes the last digit.
- **Failures are visible.** If the service stops, the Python call raises an error and the vehicle's replay is marked as failed. There is no silent switch to Python.

### Cost that remains in Python

The rules need the features too, and they stay in Python. The engine therefore still computes the 24 features itself when the C++ service is used. The benchmark compares the two inference paths, not the whole engine.

## Format on stdin and stdout

The service reads requests on stdin and answers each one on stdout, in order. Errors go to stderr. A pipe was chosen over a socket because there is one client on the same machine: it needs no port, address or authentication, nothing else can connect, and the service ends when Python does.

Frames are binary with a fixed size. Raw float32 keeps every bit, which the parity test depends on, and needs no parsing library. All values are little-endian without padding.

**Hello**, sent once by the service when the models are loaded. Python refuses a service whose layout differs from its own.

| Field | Type | Value |
|---|---|---|
| magic | 4 bytes | `VGWH` |
| version | uint32 | 1 |
| length, signals | uint32 each | 60 samples, 34 signals |
| features, channels | uint32 each | 24, 9 |
| emits_inputs | uint32 | 1 with `--emit-inputs`, otherwise 0 |

**Request**, 8,168 bytes

| Field | Type | Value |
|---|---|---|
| magic | 4 bytes | `VGWQ` |
| id | uint32 | Returned in the response |
| window | 60 x 34 float32 | One row per sample: pack voltage, current, SOC, charge status, highest and lowest temperature, then 28 cell voltages |

**Response**, 24 bytes

| Field | Type | Value |
|---|---|---|
| magic | 4 bytes | `VGWR` |
| id | uint32 | From the request |
| status | uint32 | 0: scored. 1: the window contains NaN or infinity, and the scores are NaN |
| compute_ns | uint32 | Time spent on this window inside the service |
| xgboost, cnn | float32 each | The two scores |

With `--emit-inputs`, 24 features and 9 x 60 CNN inputs follow as float32. Only the parity test uses this.

When stdin ends between two requests, the service exits with code 0. After a cut-off or unrecognised frame it exits with code 1, because it can no longer tell where the next frame starts.

## Parity with Python

<!-- generated:cpp-parity -->
Result: **passed** on 25,814 windows from 34 test vehicles.

| Compared | Largest difference | Tolerance |
| --- | --- | --- |
| Features | 0 | 1e-06 |
| CNN input channels | 9.5e-07 | 1e-06 |
| XGBoost score | 1.2e-07 | 1e-06 |
| CNN score | 0 | 1e-06 |

24 of the 24 features are identical in every window.

Decisions (score above the model's threshold) that differ: 0. Python put 6,128 windows above the XGBoost threshold and 6,157 above the CNN threshold.

The full engine, run over the same vehicles with each runtime, produced 132 events including 81 state changes. They are the same for every vehicle.
<!-- end:cpp-parity -->

CTest repeats the feature check on synthetic windows in `cpp/tests/golden.bin`, because the dataset must not be redistributed. `tests/make_golden.py` writes that file and a Python test checks that it is current. An integration test replays two vehicles over the virtual CAN bus with each runtime and compares the alerts.

## Benchmark

<!-- generated:cpp-benchmark -->
| Path, one window | p50 (us) | p95 (us) | p99 (us) | Peak memory (MB) |
| --- | --- | --- | --- | --- |
| Python, in process | 162.0 | 179.2 | 195.7 | 111.9 |
| C++, seen from Python through the pipe | 37.8 | 54.5 | 60.8 | 32.3 |
| C++, inside the service only | 28.1 | 44.7 | 49.3 | same process |

2,000 windows, 10 rounds, calls alternated. C++ through the pipe was faster in 10 of 10 rounds at p50, 10 at p95 and 10 at p99. At p50 it took 124 us less per window.

Both paths start from the same raw window and do the same work: features, CNN inputs, XGBoost and the INT8 CNN, without the Isolation Forest. Threads: intra-op 1, inter-op 1. Each memory figure is the peak of a separate process. The Python one includes the interpreter and its libraries. The C++ one still needs a Python process to feed it, so it adds to the total.

Indicative only: one laptop, no thermal control, one window at a time with nothing else running. These are not real-time or production figures, and they are not comparable with the latency of the running service, which includes other work. One window arrives every 5 minutes per vehicle, so either path is far faster than needed.
<!-- end:cpp-benchmark -->
