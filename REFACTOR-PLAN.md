# Web-Splat Refactoring Plan: Modular Mono-repo

## Overview

Refactor the codebase from a single Cargo project into a modular mono-repo with separate crates: `splats_core`, `renderer`, `viewer`, `render`, and `video`.

## Current Status

### ✅ Completed - All Crates Built Successfully

- [x] Workspace root `Cargo.toml` with dependencies
- [x] `splats_core` crate - pure Rust, no wgpu
  - camera.rs, scene.rs, pointcloud.rs, animation.rs, io/*.rs
  - Renamed from `core` to `splats_core` to avoid conflict with Rust's `core` module
- [x] `renderer` crate - wgpu rendering pipeline
  - gaussian.rs (GaussianRenderer, Display, SplattingArgs)
  - gpu_sort.rs (GPURSSorter, PointCloudSortStuff)
  - gpu_pointcloud.rs (GpuPointCloud wrapper)
  - uniform.rs (UniformBuffer)
  - stopwatch.rs (GPUStopwatch)
  - ui_renderer.rs (EguiWGPU)
  - wgpu_context.rs (WGPUContext - shared GPU initialization)
  - shaders/*.wgsl
- [x] `viewer` crate - interactive viewer with UI
  - lib.rs (WindowContext, open_window, run_wasm)
  - main.rs (binary entry point)
  - controller.rs (CameraController, Touch input handling)
  - ui.rs (UI rendering with egui)
  - utils.rs (key_to_num, RingBuffer)
- [x] `render` crate - batch rendering to PNG + benchmark
  - main.rs (render binary - renders test/train views)
  - measure.rs (benchmark binary - measures FPS)
- [x] `video` crate - video/animation rendering
  - main.rs (video binary - renders tracking shot animations)


## Directory Structure

```
web-splat/
├── Cargo.toml                    # Workspace manifest
├── splats_core/                  # Pure Rust (no GPU) ✓
│   ├── Cargo.toml               
│   └── src/
│       ├── lib.rs               ✓
│       ├── camera.rs            ✓ Camera, PerspectiveCamera, PerspectiveProjection
│       ├── scene.rs             ✓ Scene, SceneCamera, Split
│       ├── pointcloud.rs        ✓ Gaussian, PointCloud, Aabb, Covariance3D, Splat
│       ├── animation.rs         ✓ Animation, TrackingShot, Transition, Sampler
│       └── io/
│           ├── mod.rs           ✓ GenericGaussianPointCloud, InputSource
│           ├── ply.rs           ✓ PLY file reader
│           ├── sog.rs           ✓ SOG file reader
│           └── utils.rs         ✓ Helper utilities
│
├── renderer/                    # WGPU rendering pipeline ✓
│   ├── Cargo.toml              
│   └── src/
│       ├── lib.rs              ✓
│       ├── gaussian.rs         ✓ GaussianRenderer, Display, SplattingArgs
│       ├── gpu_sort.rs         ✓ GPURSSorter, PointCloudSortStuff
│       ├── gpu_pointcloud.rs   ✓ GpuPointCloud wrapper
│       ├── uniform.rs          ✓ UniformBuffer
│       ├── stopwatch.rs        ✓ GPUStopwatch
│       ├── ui_renderer.rs      ✓ EguiWGPU
│       ├── wgpu_context.rs     ✓ WGPUContext
│       └── shaders/            ✓ WGSL shaders
│
├── viewer/                     # Interactive viewer (winit + egui) ✓
│   ├── Cargo.toml              
│   ├── src/
│   │   ├── main.rs            ✓ Binary entry point
│   │   ├── lib.rs             ✓ WindowContext, open_window, run_wasm
│   │   ├── controller.rs       ✓ CameraController, input handling
│   │   ├── ui.rs              ✓ UI components
│   │   └── utils.rs           ✓ key_to_num, RingBuffer
│   └── public/                # WASM web assets (in original location)
│
├── render/                    # Batch image + benchmark renderer ✓
│   ├── Cargo.toml              
│   └── src/
│       ├── main.rs            ✓ render binary
│       └── measure.rs         ✓ measure binary  
│
└── video/                     # Video/animation renderer ✓
    ├── Cargo.toml              
    └── src/
        └── main.rs            ✓ video binary
```

## Dependency Graph

```
splats_core (pure Rust, no wgpu)
  └── Dependencies: cgmath, bytemuck, half, serde, num-traits, zip, image, ply-rs, byteorder, anyhow, log, splines, serde_json, npyz

renderer (splats_core + wgpu)
  ├── splats_core
  ├── wgpu
  ├── egui-wgpu
  └── Dependencies: wgpu, half, rayon, cgmath, bytemuck, futures-intrusive

viewer (splats_core + renderer + winit)
  ├── splats_core
  ├── renderer
  ├── winit
  ├── egui, egui-winit, egui-plot, egui-dnd
  └── Dependencies: winit, pollster (non-wasm), rand

render (splats_core + renderer)
  ├── splats_core
  ├── renderer
  └── Dependencies: image, indicatif, wgpu, cgmath, half, env_logger, futures-intrusive

video (splats_core + renderer)
  ├── splats_core
  ├── renderer
  └── Dependencies: image, indicatif, wgpu, cgmath, env_logger, futures-intrusive
```

## Module Mapping (Completed)

| Current Location | New Crate | New Path | Status |
|-----------------|-----------|----------|--------|
| `src/camera.rs` | splats_core | `splats_core/src/camera.rs` | ✓ Done |
| `src/scene.rs` | splats_core | `splats_core/src/scene.rs` | ✓ Done |
| `src/pointcloud.rs` | splats_core | `splats_core/src/pointcloud.rs` | ✓ Done |
| `src/io/*.rs` | splats_core | `splats_core/src/io/*.rs` | ✓ Done |
| `src/animation.rs` | splats_core | `splats_core/src/animation.rs` | ✓ Done |
| `src/uniform.rs` | renderer | `renderer/src/uniform.rs` | ✓ Done |
| `src/renderer.rs` | renderer | `renderer/src/gaussian.rs` | ✓ Done |
| `src/gpu_rs.rs` | renderer | `renderer/src/gpu_sort.rs` | ✓ Done |
| `src/ui_renderer.rs` | renderer | `renderer/src/ui_renderer.rs` | ✓ Done |
| `src/shaders/*.wgsl` | renderer | `renderer/src/shaders/*.wgsl` | ✓ Done |
| `src/utils.rs` (GPUStopwatch) | renderer | `renderer/src/stopwatch.rs` | ✓ Done |
| WGPUContext | renderer | `renderer/src/wgpu_context.rs` | ✓ Done |
| PointCloud (GPU wrapper) | renderer | `renderer/src/gpu_pointcloud.rs` | ✓ Done |
| `src/bin/viewer.rs` | viewer | `viewer/src/main.rs` | ✓ Done |
| `src/ui.rs` | viewer | `viewer/src/ui.rs` | ✓ Done |
| `src/controller.rs` | viewer | `viewer/src/controller.rs` | ✓ Done |
| `src/lib.rs` (WindowContext) | viewer | `viewer/src/lib.rs` | ✓ Done |
| `src/utils.rs` (key_to_num) | viewer | `viewer/src/utils.rs` | ✓ Done |
| `src/bin/render.rs` | render | `render/src/main.rs` | ✓ Done |
| `src/bin/measure.rs` | render | `render/src/measure.rs` | ✓ Done |
| `src/bin/video.rs` | video | `video/src/main.rs` | ✓ Done |


## Key Architecture Decisions

### 1. Renamed `core` to `splats_core`
Avoids shadowing Rust's built-in `core::` module

### 2. Split PointCloud into Two Types
- `splats_core::PointCloud` - Pure data (CPU-only)
- `renderer::GpuPointCloud` - Wraps PointCloud + GPU buffers/bind groups

### 3. WGPUContext in Renderer Crate
Moved from viewer to renderer for reuse by render and video crates

### 4. Public `point_cloud` Field in GpuPointCloud
Allows access to inner PointCloud data for operations that don't need GPU


## Import Path Changes

| Old | New |
|-----|-----|
| `use web_splats::{...}` | `use splats_core::{...}` for data types |
| `use web_splats::GaussianRenderer` | `use renderer::GaussianRenderer` |
| `use web_splats::PointCloud` | `use splats_core::PointCloud` |
| `use web_splats::Scene` | `use splats_core::Scene` |
| `use web_splats::io::InputSource` | `use splats_core::io::InputSource` |
| `use web_splats::Camera` | `use splats_core::Camera` |
| `use web_splats::Animation` | `use splats_core::Animation` |


## splats_core Public API

```rust
pub mod animation;
pub mod camera;
pub mod io;
pub mod pointcloud;
pub mod scene;

pub use animation::{Animation, Sampler, TrackingShot, Transition};
pub use camera::{Camera, PerspectiveCamera, PerspectiveProjection};
pub use io::{GenericGaussianPointCloud, InputSource};
pub use pointcloud::{Aabb, Covariance3D, Gaussian, PointCloud, Splat};
pub use scene::{Scene, SceneCamera, Split};
```

## Build Commands

```bash
# Build all crates
cargo build --workspace

# Build individual binaries
cargo build --release --bin viewer    # Interactive viewer
cargo build --release --bin render    # Batch renderer
cargo build --release --bin measure   # Benchmark tool
cargo build --release --bin video     # Video renderer
```


## Remaining Warnings (Cosmetic)

- Some unused fields/imports in splats_core (MetaMinMax, MetaShN fields)
- Unused `splat_2d_buffer` and `quantization_uniform` fields in GpuPointCloud
- `#[cfg(feature = "video")]` not defined in viewer (future feature flag)
- Deprecated wgpu API aliases in video crate (ImageCopyBuffer -> TexelCopyBufferInfo)


## Notes

- All crates build successfully with `cargo build --workspace`
- The original `src/` directory remains intact as a reference until fully migrated
- Shader files have been moved to `renderer/src/shaders/`
- WASM support maintained via `viewer` crate lib target
