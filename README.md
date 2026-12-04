# Apeiron — High-Performance GPU & Multi-Core CPU Fractal Explorer

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/CUDA-Hardware_Accelerated-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA Accelerated" />
  <img src="https://img.shields.io/badge/GUI-PyQt5-41CD52?style=for-the-badge&logo=qt&logoColor=white" alt="PyQt5" />
  <img src="https://img.shields.io/badge/Precision-10%5E--646M_FloatExp-9945FF?style=for-the-badge" alt="Deep Zoom FloatExp" />
  <img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" alt="License" />
</p>

<p align="center">
  <img src="images/fractal_image_1280x720_2xSSAA_-6.500000e-01_0.000000e+00_4.000000e+00.png" alt="Apeiron Mandelbrot Overview" width="100%" />
</p>

**Apeiron** is an advanced, real-time fractal visualization and rendering application designed for ultra-deep-zoom exploration down to $10^{-646,000,000}$. Powered by NVIDIA CUDA and multi-core CPU Numba JIT kernels, Apeiron provides continuous real-time navigation, chained bilinear approximation (BLA), Taylor series acceleration (BBSA), dynamic exponent scaling (FloatExp), automated glitch detection and reference rebasing, real-time palette phase shifting, multi-waypoint camera fly-throughs, multi-format ultra-high-resolution image/video export, scale-space arc-length camera pathing, and HDR10/HLG support.

---

## Key Features

### 1. Multi-Precision Computational Engine
* **FP64 (Standard 64-bit IEEE Floats)**: Real-time overview exploration ($w \ge 10^{-12}$) at $> 100$ frames per second.
* **Double-Double (DD / 106-bit Floating Point)**: Native Dekker-split arithmetic providing ~31 decimal digits of precision down to $w = 10^{-24}$ when `1e-24 (DD)` mode is selected, avoiding arbitrary-precision overhead.
* **Arbitrary-Precision Perturbation Theory**: High-precision reference orbit calculations with GMPY2 / Decimal coupled with high-speed perturbation iterations ($10^{-300} \le w < 10^{-12}$).
* **FloatExp Dynamic Exponent Scaling**: Subnormal-free scaled exponent perturbation ($\Delta z \cdot 2^{E_{\text{scale}}}$) unlocking deep zooms potentially down to $w = 10^{-646,000,000}$ without hardware underflow.

### 2. Algorithmic Acceleration & Glitch Correction
* **BBSA (Bivariate Bilinear Series Approximation)**: Dedicated 4th-order and 8th-order Horner-evaluated Taylor polynomial series expansions to skip initial iterations from step 0 within strict error bounds for analytic formulas (Mandelbrot, Julia Set Mandelbrot, General Mandelbrot) in standard perturbation ($w \ge 10^{-300}$).
* **Chained BLA (Bilinear Approximation)**: Precomputes a hierarchical dyadic leap table along the reference orbit ($L = 2^d$, $d \in [0, 15]$) enabling multi-thousand-step geometric leaps throughout the trajectory within monotonic valid perturbation radii, achieving up to $50\times - 300\times$ speedups over standard perturbation. Implemented for analytic formulas—Mandelbrot, Julia Set (Mandelbrot), and General Mandelbrot ($z^n + kz + c$)—across both CUDA GPU and multi-core CPU backends (Burning Ship formulas use standard / FloatExp perturbation directly). Below $w = 10^{-300}$ (FloatExp), BBSA automatically restricts to `Off` and `Chained BLA`.
* **Auto Rebasing**: Multi-pass automatic reference orbit rebasing powered by the Pauldelbrot metric and strict glitch metric, with complete feature and precision parity across standard perturbation ($10^{-12} \to 10^{-300}$) and ultra-deep FloatExp ($10^{-300} \to 10^{-646,000,000}$) on both CUDA GPU and multi-core CPU backends.
* **Strict Metric Fallback**: Multi-pass rebasing combined with tiered fallback evaluation: GPU-accelerated FP64 ($w \ge 10^{-12}$), Double-Double ($10^{-24} \le w < 10^{-12}$), and 34-limb fixed-point multi-limb arithmetic ($10^{-310} \le w < 10^{-24}$ for Mandelbrot, Burning Ship, and Julia sets), with multi-threaded CPU arbitrary-precision (`GMPY2` / `Decimal`) fallback for General Mandelbrot below $10^{-24}$ and for all formulas below $10^{-310}$, supporting all active colormaps and 16-bit HDR dynamics.

### 3. Dual Compute Backends & Unified Architecture
* **NVIDIA CUDA GPU Backend**: Asynchronous CUDA streams, pinned host memory double-buffering, and zero-allocation scratch buffer pools for maximum frame throughput, accelerating FP64, Double-Double, Perturbation, FloatExp, Chained BLA, and adaptive SSAA.
* **Multi-Core CPU Backend**: Parallel multi-threaded Numba JIT engine supporting FP64, Double-Double, Perturbation, FloatExp, and Chained BLA with full glitch-correction parity and cache-aligned multi-thread supersampling.

### 4. 5 Fractal Formulas & Generalized Smooth Potential
1. **Mandelbrot Set** ($z \leftarrow z^2 + c$) 
2. **Burning Ship Fractal** ($z \leftarrow (|\text{Re}(z)| + i|\text{Im}(z)|)^2 + c$) 
3. **Julia Set (Mandelbrot)** ($z \leftarrow z^2 + j$) 
4. **Julia Set (Burning Ship)** ($z \leftarrow (|\text{Re}(z)| + i|\text{Im}(z)|)^2 + j$) 
5. **General Mandelbrot / Multibrot** ($z \leftarrow z^n + (k_r + i k_i)z + c$) 

### 5. Color Schemes, Real-Time Phase Shifts & Aesthetics
* **12 Continuous Color Transfer Functions**: Sqrt Fold, Logarithmic, Sigmoidal Tanh, Exponential Flare, High-Frequency Ripples, Golden Ratio Dual Sine, Cosine Smooth, Harmonic Cascade, Quintic S-Curve, Chirp Sweep, Soft Damping, and Histogram Equalized. Transfer functions use smooth periodic folding, trigonometric waves, damped exponential curves, or real-time 65,536-bin screen-space CDF equalization (`Histogram Equalized`, which executes glitch rebasing/fallback before building the CDF).
* **Adaptive SSAA (up to 8x SSAA)**: Edge-detection supersampling supporting 1x, 2x, 4x, 6x, and 8x SSAA with on-the-fly sub-pixel accumulation.
* **16-bit Deep Color / HDR**: Full HDR10 (PQ / SMPTE ST 2084) and HLG (ARIB STD-B67) 10-bit video output, plus 16-bit PNGs backed by a streaming pure-Python `zlib` PNG encoder that bypasses Qt's ~2 GiB `QImage` limit for gigapixel 8-bit and 16-bit exports.
* **Instant Iteration-Cache Recoloring Engine (~0.08ms GPU / ~1ms CPU)**: Switching color schemes, shifting palette phases, or adjusting density and contrast re-shades the viewport from cached screen-space iteration buffers (`d_iter_buf` / `h_iter_buf`) without recalculating reference orbits, BLA leap tables, or escape iterations at `1x` SSAA and during 60 FPS live palette playback (without overwriting coordinate inputs or re-running adaptive iteration probes). When `SSAA > 1x`, static scheme/colormap/density/contrast edits re-render with full SSAA, and stopping live playback (<kbd>Space</kbd>) automatically restores crisp SSAA.
* **Over 1,500+ Curated Colormaps**: Full integration with Matplotlib and Palettable suites across 10 specialized categories (**★ Popular / Recommended**, **CartoColors**, **cmocean**, **ColorBrewer2**, **Cubehelix**, **Light & Bartlein**, **matplotlib**, **MyCarta**, **Scientific**, **Tableau**) with instant real-time search.
* **Real-Time Palette Phase Shifts**: Rotate and animate palette phase contours on the fly in real time via sidebar controls or instant hotkeys (`[` and `]`), with 60 FPS live animation playback (<kbd>Space</kbd>).
* **Unified 2-Parameter Tuning (Density & Contrast / Curve)**: Dynamically modulate cycle density (frequency $\in [0.001, 10.0]$) and non-linear contrast/curvature response ($\in [0.001, 10.0]$) across all transfer functions in real time with automatic default reset on scheme switch.
* **Dynamic Color Cycling in Videos**: Set rotation speed (`rev/sec`) to continuously animate color cycle transitions throughout exported animations.

### 6. Export Studio
* **Ultra-High Resolution Image Export (Save PNG)**: Renders up to 16K+ PNGs with SSAA memory safety diagnostics, 16-bit deep color, a streaming gigapixel PNG writer (bypassing Qt's ~2 GiB `QImage` limit), exact Decimal-precision filename tags, and optional **32-strip rendering** for bounded VRAM usage and single-pass per-strip progress.
* **Image Zoom (Multi-Waypoint Sequence Export)**: Exports sequenced image frames along deep-zoom trajectories or across multi-waypoint camera paths using piecewise logarithmic scale-space interpolation with focal-point tracking. Features session state persistence (`<prefix>_session.json`, default `fractal_seq_session.json`, and **Load Session...** restoring waypoints, resolution, SSAA, HDR/HUD flags, and full render parameters), resume/skip with PNG integrity validation (signature, resolution, bit depth, and `IEND` chunk), automatic 60 FPS frame count calculation, and optional **32-strip rendering** with per-frame progress.
* **Video Zoom (Cinematic MP4 / WebM Export)**: Multi-keyframe camera fly-through paths parameterized by cumulative scale-space arc-length and logarithmic focal tracking for uniform, constant perceived optical velocity across arbitrarily many waypoints.
* **Image Mosaic (Tile Grid Export)**: Multi-tile partitioned rendering with zero-overlap global pixel stepping, uniform effective iteration budgets across tiles, automatic seamless stitching (supporting gigapixel streaming PNG output and graceful OOM handling that preserves individual tiles), memory safety diagnostics, per-tile telemetry HUD overlays, and optional **32-strip rendering** per tile.
* **k-Morph Image Sequence Export**: Exports high-resolution PNG image sequences continuously morphing General Mandelbrot $k = k_r + i k_i$ parameters across user-defined ranges with optional **32-strip rendering**.
* **Parameter Morphing Video (k-Morph Video)**: Smooth animations morphing General Mandelbrot complex constant $k = k_r + i k_i$ across time for a chosen fixed polynomial power $n$ (`2`–`60`).
* **Iteration Reveal Timelapse**: Sweeps `Max Iter` across `1` to `1,000,000` (supporting both ascending and descending ranges, with `End` defaulting to the canvas's active `Max Iter` and `Dynamic Iter` forced `Off`) on fixed coordinates across logarithmic or polynomial curves to visualize fractal structures progressively emerging.
* **Striped Rendering & Per-Strip Progress (32 Strips)**: Available across all image export dialogs (Save PNG, Image Zoom, Image Mosaic, k-Morph Image). Partitions each image or tile into 32 horizontal strips in a single pass per strip with the active SSAA factor, reusing GPU device buffers to keep VRAM strictly bounded even on 16K renders or deep FloatExp zooms with large BLA tables, while displaying live progress (`Fractal: X / 32 strips` at 1x or `SSAA Nx: X / 32 strips` at 2x–8x) and locking the toggle during rendering.
* **Live Calculation Preview HUD (256x144)**: Optional live thumbnail HUD embedded directly inside export dialogs showing calculated frames in real time with dynamic mid-render toggling.
* **Constant Rate Factor (CRF) Quality Mode**: Switch between Target Bitrate (kbps) and visually lossless CRF encoding (CRF 14–18) across `NVIDIA NVENC (Hardware H.264 / HEVC)`, `NVIDIA NVENC AV1 (Hardware RTX 40+)`, `Software (CPU libx264 / libx265)`, `AV1 (CPU libaom-av1)`, and `VP9 WebM (CPU libvpx-vp9)` encoders.
* **Top-Left Telemetry HUD Badge**: Compact, semi-transparent glassmorphic badge rendering `Center: (X, Y) | Width: W | Scale: S | Iter: N` directly onto image frames, tiles, and videos with symmetrical vertical/horizontal padding. Blended strictly over the local badge ROI to preserve full 16-bit HDR dynamic range without downsampling untouched pixels.
* **Live Julia HUD Inspector**: Real-time live Julia set preview HUD tracking mouse hover coordinates over the complex plane with double-click instant jump.

---

## Deep Zoom Gallery

Below are actual renders produced directly with Apeiron across diverse coordinate depths and formulas:

| Burning Ship Exploration ($w = 0.18$) | Seahorse Valley Minibrot ($w = 10^{-10}$) | Ultra-Deep Perturbation ($w = 10^{-160}$) |
|:---:|:---:|:---:|
| <img src="images/fractal_image_1280x720_2xSSAA_-1.750000e+00_3.000000e-02_1.800000e-01.png" width="100%" alt="Burning Ship Fractal" /> | <img src="images/fractal_image_1280x720_2xSSAA_-7.436439e-01_1.318259e-01_1.000000e-10.png" width="100%" alt="Mandelbrot Seahorse Valley 1e-10" /> | <img src="images/fractal_image_1280x720_2xSSAA_-8.398228e-01_-2.229643e-01_1.000000e-160.png" width="100%" alt="Ultra-Deep Zoom 1e-160" /> |
| Center: `(-1.75, 0.03)` | Center: `(-0.743644, 0.131826)` | Center: `(-0.839823, -0.222964)` |

---

## Installation & Setup

### Prerequisites
* **Python 3.9+** (Anaconda / Miniconda recommended)
* **NVIDIA GPU** with CUDA compute capability $\ge 5.0$ (Optional; multi-core CPU mode included)
* **FFmpeg** (Bundled via `imageio-ffmpeg` or available on your system `PATH`)

### 1. Clone the Repository
```bash
git clone https://github.com/szabolcsmeszaro-arch/Fractura.git
cd Fractura
```
*(Or clone into `Apeiron` directory)*:
```bash
git clone https://github.com/szabolcsmeszaro-arch/Fractura.git Apeiron
cd Apeiron
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```
*Or install packages individually (note `numpy<=2.3` compatibility per `requirements.txt`):*
```bash
pip install "numpy>=1.22.0,<=2.3" numba PyQt5 matplotlib palettable psutil imageio-ffmpeg pillow gmpy2
```

> [!NOTE]
> **GMPY2 Acceleration**: `gmpy2` provides ~10× faster arbitrary-precision reference orbit calculations for deep zooms ($w < 10^{-12}$). If `gmpy2` is not installed on your system, Apeiron automatically falls back to Python's built-in `decimal` module without any loss of precision.

---

## Running Apeiron

Launch the desktop explorer directly:
```bash
python apeiron.py
# or
python main.py
```
*(On Windows, you can also double-click `run_apeiron.bat`)*.

---

## Navigation, Gestures & Hotkeys

| Gesture / Input | Action | Description |
|---|---|---|
| **Left-Click + Drag** | **Pan / Move** | Drag the canvas continuously in any direction across the complex plane. |
| **Mouse Wheel Up** | **Zoom In** | Smooth geometric magnification scaled by the active **Wheel Zoom** factor (default $1.25\times$) centered precisely on your cursor position. |
| **Mouse Wheel Down** | **Zoom Out** | Smooth geometric demagnification scaled by the active **Wheel Zoom** factor (default $1.25\times$) centered precisely on your cursor position. |
| **Right-Click** | **Custom Factor Zoom In** | Rapid magnification centered directly on the cursor coordinate scaled by the active **Zoom Factor** (default $5\times$). |
| **Left Double-Click** | **Julia Jump / Waypoint** | When Julia HUD is visible, jumps viewport into the selected Julia set; otherwise records a flight waypoint / keyframe at the cursor coordinate. |
| **`Space`** | **Toggle Live Palette Animation** | Starts or pauses continuous 60 FPS real-time palette phase cycling (ignored when focused in text fields, spinboxes, combo boxes, or the colormap list, or when modifier keys are held). |
| **`R`** | **Reset Viewport** | Performs a full factory reset of fractal type, coordinates, width, max iter, colormap, color scheme, precision, BBSA, glitch mode, dynamic iter, SSAA, color tuning, and waypoints (ignored in text/list/combo controls or with modifier keys). |
| **`H`** | **Toggle Waypoints Overlay** | Toggles visibility of camera waypoint beacon pins, framing boxes, and focal-tracked flight trajectories (ignored in text/list/combo controls or with modifier keys). |
| **`[`** | **Palette Phase Step -** | Shifts the palette phase contour backward by `-0.02` in real time. |
| **`]`** | **Palette Phase Step +** | Shifts the palette phase contour forward by `+0.02` in real time. |
| **`Enter`** | **Apply Coordinate / Scale Inputs** | In Center X, Center Y, Width, or Scale input fields, applies values immediately (equivalent to clicking **Set**). |
| **Zoom In / Out Buttons** | **Stepped Factor Zoom** | Multiplies or divides viewport width from screen center by the configured **Zoom Factor** value. |

---

## Detailed Main Window GUI Reference

<p align="center">
  <img src="images/main_window.png" alt="Apeiron Main GUI Breakdown" width="100%" />
</p>

### Row 1: Main Toolbar & Export Studio

* **Presets**:
  * Opens the preset manager to browse, load, rename, delete, import/export, and jump between curated deep-zoom coordinates. Custom bookmarks are automatically loaded on startup and auto-persisted to `user_bookmarks.json`, while **Reset Defaults** restores built-in presets from `presets.json`. Includes an instant search filter allowing fast live filtering across bookmark titles, descriptions, and fractal types.
* **Export Studio Buttons** *(export dialogs display amber busy feedback on their active render/save button while running)*:
  * **Save PNG**: Renders ultra-high-resolution images (up to 16K+) with 16-bit deep color, gigapixel streaming PNG support, memory safety diagnostics, and top-left telemetry HUD overlay. Features an optional **Striped Rendering (32 Strips)** mode with a single-pass per-strip progress bar (`Fractal: X / 32 strips` or `SSAA Nx: X / 32 strips`) to keep GPU VRAM consumption strictly bounded on massive resolutions.
  * **Image Zoom**: Renders sequential image frames along deep-zoom trajectories or across arbitrarily many waypoints recorded via double-click on the canvas using piecewise focal-tracked logarithmic interpolation. Supports session save/reload (`<prefix>_session.json`, default `fractal_seq_session.json`), PNG integrity validation when resuming existing frames, automatic 60 FPS duration calculation, optional **32-strip rendering** with intra-frame progress, and live 256x144 calculation preview HUD.
  * **Image Mosaic**: Renders partitioned tile grids with zero-overlap global pixel stepping, uniform effective iteration budgets, automatic seamless stitching (with streaming gigapixel PNG support and graceful OOM tile preservation), memory safety diagnostics, per-tile telemetry HUD overlays, optional **32-strip rendering** per tile with intra-tile progress, and live 256x144 calculation preview HUD.
  * **Video Zoom**: Unified video generator supporting both direct zoom-in animations and multi-waypoint piecewise focal-tracked camera paths with cumulative scale-space arc-length speed and live 256x144 calculation preview HUD.
  * **k-Morph Image**: Exports high-resolution PNG image sequences interpolating General Mandelbrot complex parameters $k = k_r + i k_i$ across user-specified ranges with optional **32-strip rendering** and live calculation preview HUD.
  * **k-Morph Video**: Exports smooth animations morphing General Mandelbrot complex constant $k = k_r + i k_i$ across time at a chosen fixed polynomial power $n$ (`2`–`60`) with live preview HUD.
  * **Iter Reveal**: Sweeps iteration depth (`1` to `1,000,000`, ascending or descending, defaulting `End` to active `Max Iter` with `Dynamic Iter` forced `Off`) across time on fixed coordinates to capture progressive emergence or retraction of fractal filaments.
* **Julia HUD**:
  * Toggles the live floating **Julia Set Preview HUD**. When enabled, hovering your mouse anywhere over the Mandelbrot or Burning Ship canvas computes and displays a real-time preview of the Julia set corresponding to that exact complex coordinate ($c$). Double-clicking any point instantly jumps the viewport to that Julia set.
* **Waypoints Overlay (`Waypoints: ON` / `Waypoints: OFF`)**:
  * Toggles the interactive camera flight path overlay displaying numbered beacon pins (`1`, `2`, `3`...), target framing boxes, and glowing antialiased piecewise focal-tracked trajectory curves.
  * **Smart Auto-Activation**: Automatically activates whenever **Image Zoom** or **Video Zoom** studio dialogs are opened, remaining active until all waypoint dialogs are closed. Can also be toggled manually at any time via toolbar or <kbd>H</kbd>.

---

### Row 2: Formula, Iteration Budget, Antialiasing & Canvas Engine

* **Fractal Type**:
  * **Mandelbrot**: Classic $z \leftarrow z^2 + c$ quadratic polynomial (default center: `(-0.65, 0.0)`, width: `4.0`).
  * **Burning Ship**: Non-analytic absolute value variant $z \leftarrow (|\text{Re}(z)| + i|\text{Im}(z)|)^2 + c$ (default center: `(-0.45, 0.5)`, width: `3.5`).
  * **Julia Set (Mandelbrot)**: Julia set parameterized by constant complex seed $c = j_x + i j_y$ (default seed: `-0.67 + 0.37i`, center: `(0.0, 0.0)`, width: `3.5`).
  * **Julia Set (Burning Ship)**: Burning Ship Julia set parameterized by $c = j_x + i j_y$ (default seed: `0.35 - 0.05i`, center: `(0.0, 0.0)`, width: `4.0`).
  * **General Mandelbrot**: Generalized multi-degree polynomial with complex linear drift $z \leftarrow z^n + (k_r + i k_i)z + c$ (default center: `(0.0, 0.0)`, width: `4.0`, $n = 3, k = 0.25 + 1.0i$).
* **Max Iter**:
  * Sets the escape-time iteration ceiling (configurable default: `DEFAULT_MAX_ITER = 500`, maximum: `GLOBAL_MAX_ITER = 500,000,000`). Higher values resolve intricate filaments and boundary details in deep zooms.
* **AA (Antialiasing / SSAA Factor)**:
  * **1x (Off / Fastest)**: Single sample per pixel for maximum real-time interactive framerate.
  * **2x (SSAA)**: 4 sub-pixel samples evaluated on boundary edges detected by the edge-detection pass.
  * **4x (SSAA)**: 16 sub-pixel samples evaluated on detected edges for publication-grade edge fidelity.
  * **6x (SSAA)**: 36 sub-pixel samples evaluated on detected boundary edges.
  * **8x (SSAA / Slowest)**: 64 sub-pixel samples for extreme ultra-high-definition smoothing.
* **AA Edge Tol (Antialiasing Edge Tolerance)**:
  * Configures the edge-detection derivative threshold (range: `0.001` to `2.000`, default `0.350`). Smaller values trigger supersampling on subtle color transitions; higher values restrict SSAA only to sharp boundary silhouettes.
* **Device (`GPU` / `CPU`)**:
  * Switches compute backend on the fly. `GPU` uses asynchronous NVIDIA CUDA kernels; `CPU` uses multi-threaded Numba JIT.
* **Cores (Thread Count)**:
  * Active when `CPU` backend is selected. Configures parallel worker threads (1 up to system hardware thread count).
* **Canvas (Viewport Resolution)**:
  * Selects the interactive rendering viewport resolution: `480x270`, `640x360`, `960x540`, or `1280x720`.
  * **Fixed Window Stability**: The main window maintains a fixed, stable outer window height when switching to smaller canvas sizes, ensuring responsive real-time previewing without abrupt window resizing or layout collapse.

---

### Row 3: Mathematical Precision, Perturbation & Scalability

* **Min Width (Precision Mode)**:
  * **1e-12 (FP64)**: Standard IEEE 64-bit hardware floats. Ultra-fast overview exploration clamped at $10^{-12}$.
  * **1e-24 (DD)**: 106-bit Double-Double Dekker arithmetic providing ~31 decimal digits down to $10^{-24}$ (width clamped at $10^{-24}$) without arbitrary-precision overhead.
  * **1e-300 (Perturbation)**: Arbitrary-precision reference orbit calculation with Taylor series / BLA perturbation down to $10^{-300}$. Navigation is strictly clamped to $10^{-300}$. Operates on a tiered hierarchy using hardware FP64 above $10^{-12}$ and standard perturbation between $10^{-12}$ and $10^{-300}$.
  * **1e-10000+ (Floatexp)**: Unlocks extreme deep zoom exploration down to $w = 10^{-646,000,000}$. Operates on a tiered hierarchy using hardware FP64 for $w \ge 10^{-12}$, standard perturbation for $10^{-300} \le w < 10^{-12}$, and dynamically scaled FloatExp perturbation below $10^{-300}$.
* **BBSA (Bivariate Bilinear Series Approximation)**:
  * **Off**: Standard step-by-step perturbation recurrence iteration.
  * **4th-order**: Evaluates a 4th-order Horner Taylor series expansion for analytic formulas (Mandelbrot, Julia Set Mandelbrot, General Mandelbrot), skipping initial iterations per pixel within strict error tolerances ($\epsilon \le 10^{-4}$).
  * **8th-order**: Evaluates an 8th-order Horner Taylor series expansion for analytic formulas, skipping deeper initial iteration blocks in a single evaluation step.
  * **Chained BLA**: Hierarchical dyadic bilinear approximation leap table ($L = 2^d$), skipping multi-thousand-step blocks throughout the trajectory at up to $50\times - 300\times$ speedups across analytic formulas (Mandelbrot, Julia Set Mandelbrot, General Mandelbrot) on both CUDA GPU and multi-core CPU. Below $w = 10^{-300}$ (FloatExp), BBSA options automatically restrict to `Off` and `Chained BLA`.
* **Glitch Corr (Glitch Detection & Healing)**:
  * **Off (Single-Ref)**: Standard perturbation using a single central reference orbit.
  * **Pauldelbrot**: Automatically detects glitching pixels using the Pauldelbrot metric and performs multi-pass reference orbit rebasing to heal artifacts on both Perturbation and FloatExp backends across CUDA GPU and multi-core CPU.
  * **Strict Metric**: Multi-pass rebasing combined with tiered residual fallback—GPU FP64 ($w \ge 10^{-12}$), GPU Double-Double ($10^{-24} \le w < 10^{-12}$), GPU 34-limb fixed-point multi-limb arithmetic ($10^{-310} \le w < 10^{-24}$ for Mandelbrot, Burning Ship, and Julia sets), and multi-threaded CPU arbitrary-precision (`GMPY2` / `Decimal`) fallback for General Mandelbrot below $10^{-24}$ and all formulas below $10^{-310}$.
* **Dynamic Iter (Adaptive Iteration Scaling)**:
  * **Off**: Strict adherence to the manual `Max Iter` value.
  * **On (Sqrt Scaling)**: Dynamically scales iterations continuously based on logarithmic zoom depth with a square root growth factor ($1 + 0.85\sqrt{\log_{10}(4/w)}$).
  * **On (Linear Scaling)**: Scales iteration depth smoothly and linearly with magnification depth ($1 + 0.35\log_{10}(4/w)$).
  * **On (Adaptive Preview)**: Probes a low-resolution sampling grid across the current view and computes the exact iteration threshold required to resolve visible structures.
* **Zoom Factor (Multiplier Input)**:
  * Multiplier for Zoom In/Out buttons and Right-Click zoom (range: `1.0` to `1000.0`, default: `5.0`).
* **Wheel Zoom (Multiplier Input)**:
  * Multiplier for mouse wheel zoom in / out (range: `1.001` to `1000.0`, default: `1.25`).

---

### Row 4: Viewport Coordinates & Real-World Physical Scale Navigation

* **Center X ($c_x$) & Center Y ($c_y$)**:
  * High-precision decimal string inputs for the center coordinate of the viewport. Supports full copy/paste of arbitrary-precision coordinates with hundreds of digits.
* **Width ($w$)**:
  * Horizontal span of the viewport in the complex plane ($4.0$ down to $10^{-646,000,000}$).
* **Scale (Physical & Astronomical Scale Input)**:
  * Interactive text box displaying and parsing real-world physical scale units directly with arbitrary-precision scientific notation (e.g. `1.36e+24 U` for widths below $10^{-50}$, formatted in $O(1)$ time). You can type any metric or astronomical scale (e.g. `10 AU`, `4.2 ly`, `500 km`, `50 m`, `30 cm`, `1.36e+24 U`) and press Enter or click **Set** (validated strictly; invalid values show a warning) to automatically set the corresponding complex plane width. Supported units:
    * **Astronomical**: Universe (`U`), Milky Way (`MW`), Light-Years (`ly`), Astronomical Units (`AU`)
    * **Metric**: Kilometers (`km`), Meters (`m`), Centimeters (`cm`).
* **Navigation Control Buttons (`Set`, `Reset`, `Zoom In`, `Zoom Out`)**:
  * **Set**: Applies manual text edits in Center X, Center Y, Width, or Scale to the viewport (Shortcut: <kbd>Enter</kbd> inside any input field).
  * **Reset**: Restores factory defaults for center coordinates, width, and iteration budget (Shortcut: <kbd>R</kbd>).
  * **Zoom In**: Geometric magnification centered on the viewport scaled by the configured **Zoom Factor** multiplier.
  * **Zoom Out**: Geometric demagnification centered on the viewport scaled by the configured **Zoom Factor** multiplier.
* **Julia Parameters ($j_x, j_y$)**:
  * Dynamically displayed when a Julia set fractal type is active; defines the fixed complex seed $c = j_x + i j_y$ (default: `-0.67, 0.37` for Mandelbrot Julia; `0.35, -0.05` for Burning Ship Julia).
* **General Mandelbrot Parameters ($n, k_r, k_i$)**:
  * Dynamically displayed when General Mandelbrot is active; configures the polynomial power exponent $n$ and complex coefficient $k = k_r + i k_i$.

---

### Sidebar: Real-Time Color Studio & Colormap Library

* Located on the left-hand panel:

* **Color Scheme (12 Continuous Transfer Functions)**:
  * Maps continuous normalized escape iteration values into smooth cyclic palette lookups:
    1. **Sqrt Fold**: Balanced square-root folded palette distribution.
    2. **Logarithmic**: Broad dynamic range for high-iteration fields.
    3. **Sigmoidal Tanh**: High-contrast dramatic banding.
    4. **Exponential Flare**: Bright glowing highlights near boundary filaments.
    5. **High-Frequency Ripples**: Ultra-dense micro-contour waves.
    6. **Golden Ratio Dual Sine**: Harmonious irrational-ratio interference waves.
    7. **Cosine Smooth**: Classic harmonic sinusoidal wave.
    8. **Harmonic Cascade**: Multi-harmonic cascading frequencies.
    9. **Quintic S-Curve**: Smooth polynomial transition with soft falloffs.
    10. **Chirp Sweep**: Frequency-modulated chirped color oscillations.
    11. **Soft Damping**: Gentle low-contrast pastel gradients.
    12. **Histogram Equalized**: Real-time cumulative distribution function (CDF) equalized color mapping. Calculates screen-space iteration histograms on the GPU/CPU to ensure every color in the palette occupies equal visual area, automatically maximizing contrast across deep filament fields.
* **🎨 Colormap Library**:
  * **Search Filter**: Instant real-time search across colormaps in the active category.
  * **Categorized Collections**: Over **1,500+ curated scientific and aesthetic colormaps** across 10 distinct collections:
    1. **★ Popular / Recommended**: Hand-picked crowd favorites (`inferno`, `magma`, `plasma`, `hot`, `viridis`, `cividis`, `twilight_shifted`, `ocean`, `coolwarm`, `cubehelix`, `rainbow`, etc.).
    2. **CartoColors**: High-clarity cartographic ramps.
    3. **cmocean**: Perceptually uniform oceanographic colormaps.
    4. **ColorBrewer2**: Renowned statistical and thematic palettes.
    5. **Cubehelix**: Intensity-monotonic spiraling color schemes.
    6. **Light & Bartlein**: Perceptually robust diverging and sequential palettes.
    7. **matplotlib**: Complete standard Matplotlib colormap collection.
    8. **MyCarta**: Linear luminance geological palettes.
    9. **Scientific**: Perceptually uniform scientific colormaps.
    10. **Tableau**: Elegant categorical and gradient palettes.
* **Instant Iteration-Cache Recoloring**: At `1x` SSAA and during live palette playback, adjusting palette phase, switching color schemes, or modulating density and contrast updates within sub-millisecond speeds (~0.08ms GPU / ~1ms CPU) using cached iteration data without re-evaluating fractal mathematics (and without overwriting coordinate inputs or running adaptive probes). Static edits at `SSAA > 1x` or stopping live playback re-render at the configured SSAA quality.
* **Phase Shift Spinner**:
  * Live control adjusting palette phase offset in real time with instant hardware LUT transformation. Hotkeys: <kbd>[</kbd> and <kbd>]</kbd>.
* **Density Spinbox (`0.001` to `10.000`, default `1.000`)**:
  * Controls color cycle frequency and repetition rate across all color schemes.
* **Contrast / Curve Spinbox (`0.001` to `10.000`, default `1.000`)**:
  * Controls non-linear response curves, power-law contrast, and harmonic distribution. Automatically resets to default `1.0` when switching schemes.

---

### Video & Image Export Studio & Rate Control

All export modules share a unified, high-performance rendering and encoding pipeline:

* **Scale-Space Arc-Length Pathing**: Multi-keyframe animations and image sequences are parameterized by normalized cumulative scale-space arc-length, guaranteeing uniform perceptual speed regardless of extreme scale differences ($w = 4.0 \to 10^{-646,000,000}$).
* **Image Sequence Session Save & Resume**: The Image Sequence dialog automatically saves full render metadata and waypoint sequences to `<prefix>_session.json` (default `fractal_seq_session.json`) in the target folder. Use **Load Session...** to restore waypoints, resolution, SSAA, HDR/HUD flags, and full render parameters, and keep **Resume / Skip already rendered frames** enabled to validate existing PNGs (signature, resolution, bit depth, `IEND` integrity) and continue interrupted renders cleanly.
* **Auto Frame Count Calculator**: In Image Sequence export, click **Auto (60 FPS Video Length)** to automatically compute the exact frame count matching the smooth logarithmic optical speed of a 60 fps video fly-through.
* **Live Calculation Preview HUD (256x144)**: Check `[ ] Show Live Calculation Preview (256x144 HUD)` in any export dialog to view thumbnails of calculated frames streaming in real time. Can be toggled dynamically at any time (including mid-render) with zero overhead when unchecked.
* **Dynamic Palette Cycling**: Set `Palette Cycling (rev/sec)` to create hypnotic continuous color rotation animations throughout video exports.
* **Rate Control Modes**:
  * **Constant Rate Factor (CRF)**: Quality-based variable bitrate encoding. Set CRF from `0` (lossless) to `51` (default: `16` for visually lossless output) without manual bitrate calculations.
  * **Target Bitrate (kbps)**: Fixed/average positive integer bitrate mode with presets from `5,000` to `100,000` kbps (or custom inputs).
* **Hardware & Software Encoders**:
  * **NVIDIA NVENC**: `NVIDIA NVENC (Hardware H.264 / HEVC)` (`h264_nvenc` / `hevc_nvenc`) and `NVIDIA NVENC AV1 (Hardware RTX 40+)` (`av1_nvenc`), configured with `-preset p4 -tune hq -rc:v vbr -cq:v <CRF> -b:v 0` in CRF mode.
  * **CPU Software**: High-efficiency `libx264`, `libx265`, `libaom-av1`, and `libvpx-vp9` (WebM with `-deadline good` in CRF mode or `-deadline realtime` in bitrate mode). Even dimensions are enforced for 4:2:0 video encoding.
* **Top-Left Telemetry HUD Overlay**: Embeds a semi-transparent glassmorphic HUD badge at the top-left corner displaying center coordinates, complex plane width, real-world scale metric, and iteration budget (`Center: (X, Y) | Width: W | Scale: S | Iter: N`).
* **Underflow-Proof Decimal Scientific Formatting**: Viewport width telemetry labels, export dialog readouts, and generated file names maintain full scientific precision (e.g. `_1.000000e-500.png`) even at deep zooms beyond IEEE 754 limits ($< 10^{-308}$).
* **Pre-Flight Memory Safety Diagnostics**: Estimates active frame, ring-queue, HDR/stitch conversion, and safety headroom RAM requirements across PNG, Image Sequence, Mosaic, k-Morph Image, and Video exports, warning the user before low-memory exports begin.
* **HDR10 & HLG 10-Bit Color**:
  * Native 10-bit wide-gamut BT.2020 color pipeline with SMPTE ST 2084 (PQ) and ARIB STD-B67 (HLG) mastering metadata.
* **Striped Rendering (32 Strips) & GPU Memory Safety**:
  * Eliminates full-frame intermediate GPU buffer allocations by dividing each image or tile into 32 horizontal strips rendered in a single pass per strip with the active SSAA factor.
  * Allocates only a single reusable slice buffer on the GPU (`d_strip_buf`, `d_iter_strip`), recycling it across all 32 strips. This keeps GPU VRAM consumption strictly bounded, enabling 8K and 16K exports even during deep FloatExp perturbation with large BLA tables.
  * Includes a live progress bar tracking strip completion (`Fractal: X / 32 strips` at 1x or `SSAA Nx: X / 32 strips` at 2x–8x) and locks the toggle while rendering.
* **VRAM Lifecycle Management & Scratch Pool Teardown**: Closing or cancelling any export dialog cancels active worker threads cleanly (retaining lingering QThreads safely until termination) and purges the GPU scratch buffer pool (`clear_scratch_buffer_pool()`) only once no export workers remain active. Switching fractal types, jumping to Julia sets, or closing the main window also clears caches safely (`clear_reference_orbit_cache()`, `clear_scratch_buffer_pool()`, and `clear_gpu_cmap_cache()` on exit).

---

## Status Bar Telemetry & Real-Time Diagnostics

The bottom status bar provides continuous, real-time diagnostic telemetry:

```
[Mandelbrot] | Device: GPU | Engine: FP64 | Center: (-0.650000, 0.000000) | Width: 4.000e+00 | Scale: 30.00 cm | Iter: 500 | Render: 1.25 ms (800.00 FPS)
```

| Metric Field | Description |
|---|---|
| **Fractal Title** | Displays the active fractal formula name (e.g. `[Mandelbrot]`). When a preset or bookmark is loaded, its title appears in the main window title bar (`Apeiron - <Preset Name>`). |
| **Compute Device Tag** | Indicates the active backend: `Device: GPU` or `Device: CPU (16T)` with thread count. |
| **Active Engine Tag** | Displays the real-time math engine executing the current frame: `Engine: FP64`, `Engine: Double-Double`, `Engine: Perturbation`, or `Engine: FloatExp`. |
| **Center Coordinates** | Formatted $(c_x, c_y)$ coordinates of the current viewport center. |
| **Width ($w$)** | Scientific notation zoom diameter in the complex plane (e.g. `1.000e-45`). |
| **Real-World Scale** | Relative physical scale comparison assuming a 30 cm desktop monitor, seamlessly converting complex widths into real-world units down to centimeters: <br>• **Universe ($U$)**: The diameter of the observable Universe ($8.80\times 10^{26}\text{ m}$)<br>• **Milky Way ($MW$)**: The diameter of the Milky Way ($9.46\times 10^{20}\text{ m}$)<br>• **Light-Years ($ly$)**: The distance light travels in a year <br>• **Astronomical Units ($AU$)**: Earth orbital radii around the Sun<br>• **Kilometers ($km$) / Meters ($m$) / Centimeters ($cm$)**: Macroscopic real-world metrics (down to a minimum unit of **cm**). |
| **Iteration Telemetry** | Displays base iteration budget and dynamic effective iteration count (e.g. `Iter: 500 -> 1250`). |
| **Render Benchmark** | Kernel compute time in milliseconds and real-time interactive framerate (e.g. `Render: 1.25 ms (800.00 FPS)`). |

---

## Project Structure

```
apeiron/
├── apeiron.py            # Primary desktop application entrypoint
├── main.py               # Alternative entrypoint launcher
├── color_engine.py       # Colormap harvesting, LUT generation, streaming gigapixel PNG writer, and transforms
├── config.py             # Global precision parameters, color schemes, and system constants
├── presets.json          # Curated bookmark coordinates and presets
├── user_bookmarks.json   # (Optional) User-saved custom coordinates and bookmarks
├── <prefix>_session.json # (Optional) Saved image sequence session metadata (e.g. fractal_seq_session.json)
├── requirements.txt      # Python package runtime dependencies
├── run_apeiron.bat       # 1-click Windows desktop launcher
├── LICENSE               # MIT License
├── images/               # High-resolution showcase screenshots and UI diagrams
├── math_core/
│   ├── cpu_kernels.py    # Numba multi-core CPU kernels (FP64, DD, Perturbation, FloatExp, Chained BLA, BBSA)
│   ├── cuda_kernels.py   # CUDA GPU device math, rendering kernels, FloatExp, Chained BLA, and edge detection
│   ├── engine.py         # Primary dispatcher, dynamic iteration probing, and scratch buffer pools
│   └── high_precision.py # Reference orbits (GMPY2/Decimal), FloatExp, BLA leap tables, Taylor expansion, and DD
├── ui/
│   ├── canvas.py         # Interactive Qt canvas, drag-panning, cached recoloring, focal-tracked waypoints, and Julia HUD
│   ├── dialogs_export.py # Export dialogs (PNG, sequences, mosaic grids, video studio, k-morph, iter reveal)
│   ├── dialogs_presets.py# Bookmarks and preset browser with in-place renaming & persistence
│   └── main_window.py    # Main GUI control panel, toolbar layout, and status bar
└── workers/
    ├── base.py           # Background worker thread lifecycle tracking and FFmpeg pipe streaming engine
    ├── image_workers.py  # Asynchronous workers for image, sequence, mosaic, and k-morph image exports
    └── video_workers.py  # Unified path interpolation, morphing, and iteration reveal video workers
```

---

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for more information.
