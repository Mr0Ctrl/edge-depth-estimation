# Edge Depth Estimation & Spatial Vision Engine

A lightweight, real-time C++ engine for edge spatial vision, integrating camera capture, neural face tracking, monocular depth estimation, synthetic aperture bokeh filtering, and 3D Gaussian Splatting.

---

## Quick Start (Build & Run)

```bash
# 1. Configure and build (using all CPU cores)
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

# 2. Run the real-time application
./build/bin/main
```

Press **`q`** or **`ESC`** in the application window to exit cleanly.

---

## Project Structure

```text
edge-depth-estimation/
├── CMakeLists.txt              # Root CMake configuration
├── cpp/
│   ├── CMakeLists.txt          # Library target (spatial_core) + executable (main)
│   ├── include/spatial/        # Public API headers
│   │   ├── camera.hpp          # Hardware camera capture abstraction
│   │   ├── tracker.hpp         # ITracker polymorphic tracking interface
│   │   ├── logger.hpp          # Thread-safe Logger singleton & SPATIAL_LOG_* macros
│   │   ├── profiler.hpp        # Headless Profiler & RAII ScopedTimer
│   │   ├── depth_engine.hpp    # Monocular depth inference engine (PIMPL)
│   │   ├── bokeh_filter.hpp    # [Planned] Synthetic aperture bokeh filter
│   │   └── gaussian_splat.hpp  # [Planned] 3D Gaussian splat generation & export
│   ├── src/                    # Implementations
│   │   ├── camera.cpp          # Linux V4L2 backend, MJPG decode, background worker thread
│   │   ├── tracker.cpp         # SSD-ResNet10 deep learning & fallback trackers
│   │   ├── logger.cpp          # Thread-safe sink implementation
│   │   ├── profiler.cpp        # Stage timing & summary formatter
│   │   └── depth_engine.cpp    # OpenCV DNN ONNX backend (MiDaS v2.1 Small)
│   ├── apps/
│   │   └── main.cpp            # Main loop & real-time stage profiler
│   └── data/                   # Neural network weights and model definitions
│       ├── deploy.prototxt     # SSD-ResNet10 model structure
│       ├── res10_300x300...    # SSD-ResNet10 trained weights (11MB)
│       └── model-small.onnx    # MiDaS v2.1 Small (ONNX Opset 12, 256x256)
└── prototype/                  # Python reference prototype (on prototype branch)
```

---

## Core Concepts & Design Patterns

### 1. Mechanism vs. Policy
- **Classes (`Camera`, `Tracker`)**: Act as *mechanisms*. They perform hardware communication and mathematical processing, returning success flags and data structures without terminating the application or hardcoding UI popups.
- **Application (`main.cpp`)**: Acts as *policy*. It chooses algorithms, monitors latencies, handles fallbacks, and manages rendering.

### 2. Polymorphic Strategy Pattern
All tracking algorithms implement the abstract [`spatial::ITracker`](cpp/include/spatial/tracker.hpp) interface:
- **`DnnFaceTracker`**: Deep learning SSD-ResNet10 face detector (~15ms on CPU).
- **`HaarFaceTracker`**: Classical Viola-Jones fallback with downscaled 2x grayscale buffers.
- **`CenterTracker`**: Zero-overhead fallback targeting the center of the frame for camera benchmarking.

---

### 3. PIMPL Backend Abstraction & Zero Hot-Loop Allocations
- **`DepthEngine` PIMPL**: Inference backends (`cv::dnn::Net` on Desktop, TensorRT on Jetson, NCNN/NNAPI on Android) and reusable scratch `cv::Mat` buffers live inside `DepthEngine::Impl`, keeping public headers platform-agnostic and avoiding per-frame heap allocations.
- **Headless Logging & RAII Profiling**: [`Logger`](cpp/include/spatial/logger.hpp) and [`Profiler` / `ScopedTimer`](cpp/include/spatial/profiler.hpp) decouple diagnostics from GUI windows so `spatial_core` runs identically on Desktop, headless Jetson, and Android Logcat.

---

## Real-Time Stage Profiler & Benchmarks

`Profiler::summary()` reports rolling per-stage latencies via `SPATIAL_LOG_INFO`:
```text
[INFO] FPS: 15.67 | RenderMs: 4.17ms | DepthMs: 55.23ms | TargetMs: 1.91ms | CameraMs: 2.28ms
```
- **`CameraMs`**: Wait time for the background V4L2 capture worker (`~2.3 ms` at 30 FPS with `exposure_dynamic_framerate=0`).
- **`TargetMs`**: Face detection / tracking (`DnnFaceTracker` SSD-ResNet10).
- **`DepthMs`**: Monocular depth forward pass (`MiDaS v2.1 Small` ONNX on Desktop CPU).
- **`RenderMs`**: Visualization and display event poll latency.

### Target Platform Matrix

| Target Platform | Camera Adapter | Depth Backend | Status |
| :--- | :--- | :--- | :--- |
| **Ubuntu Desktop** | `V4L2` MJPG Worker Thread | OpenCV DNN (CPU / ONNX Opset 12) | **Active (~15.7 FPS)** |
| **NVIDIA Jetson Nano** | GStreamer `nvarguscamerasrc` (IMX219 CSI) | TensorRT FP16 (`.engine`) | Planned (Phase 5) |
| **Android (NDK/JNI)** | `CameraX` / `Camera2` via JNI | NCNN / ONNX Runtime / NNAPI | Planned (Phase 5) |

---

## Complete Documentation & Roadmap

For in-depth architectural details, performance optimization strategies (such as multi-threaded capture decoupling), future AI model integration guidelines, and the phase-by-phase development task list, see:
- [`architecture_and_roadmap.md`](architecture_and_roadmap.md)
