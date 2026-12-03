from collections import deque
from dataclasses import replace
from decimal import Decimal, getcontext
import decimal
import json
import math
import os
import queue
import threading
import time
from numba import cuda
import numpy as np

from color_engine import save_image_buffer
from config import (
    RenderParameters, catmull_rom_spline, decimal_interpolate_scale,
    decimal_log10, draw_video_hud_overlay, ensure_decimal_precision
)
from math_core.cuda_kernels import HAS_CUDA
from math_core.engine import compute_dynamic_max_iter, render_frame, recolor_frame
from workers.base import (
    BaseFractalWorker, acquire_worker_slot, release_worker_slot,
    downsample_to_preview_256x144, safe_queue_drain_and_terminate
)


def render_frame_with_strips(base_params, worker, n_strips=32, d_strip_buf=None, d_iter_strip=None):
    """Renders a frame in n_strips horizontal slices.
    Reuses d_strip_buf and d_iter_strip to minimize GPU VRAM allocations.
    Renders each slice with the configured SSAA factor in a single optimal pass,
    preventing duplicate base-pass evaluations.
    """
    target_h = base_params.target_h
    target_w = base_params.target_w
    n_strips = max(1, min(int(n_strips), int(target_h)))
    plot_width = base_params.plot_width_dec
    aspect_ratio = Decimal(target_h) / Decimal(target_w)
    plot_height = plot_width * aspect_ratio

    strip_h_base = target_h // n_strips
    remainder = target_h % n_strips
    max_strip_h = strip_h_base + (1 if remainder else 0)

    dtype_val = np.uint16 if base_params.is_hdr else np.uint8
    use_gpu = (base_params.compute_device == "GPU" and HAS_CUDA)

    if use_gpu:
        if d_strip_buf is None or d_strip_buf.shape[0] < max_strip_h or d_strip_buf.shape[1] < target_w:
            d_strip_buf = cuda.device_array((max_strip_h, target_w, 3), dtype=dtype_val)
        if d_iter_strip is None or d_iter_strip.shape[0] < max_strip_h or d_iter_strip.shape[1] < target_w:
            d_iter_strip = cuda.device_array((max_strip_h, target_w), dtype=np.float32)

    h_rgb_buf = base_params.h_rgb_buf

    stage_label = f"SSAA {base_params.ssaa_factor}x" if base_params.ssaa_factor > 1 else "Fractal"
    if worker is not None and hasattr(worker, 'strip_progress_updated'):
        worker.strip_progress_updated.emit(0, n_strips, stage_label)

    for s in range(n_strips):
        if worker is not None and worker.is_cancelled:
            return None
        row_start = s * strip_h_base + min(s, remainder)
        row_end = row_start + strip_h_base + (1 if s < remainder else 0)
        sh = row_end - row_start
        if sh <= 0:
            continue

        strip_center_row = (row_start + row_end - 1) / 2.0
        full_center_row = (target_h - 1) / 2.0
        pixel_offset = strip_center_row - full_center_row
        parent_dy = (plot_height / Decimal(target_h - 1)) if target_h > 1 else Decimal(0)
        strip_cy = base_params.center_y_dec - Decimal(str(pixel_offset)) * parent_dy
        strip_plot_h = Decimal(max(0, sh - 1)) * parent_dy

        h_strip = h_rgb_buf[row_start:row_end]
        strip_d = d_strip_buf[:sh] if d_strip_buf is not None else None
        d_iter_s = d_iter_strip[:sh] if d_iter_strip is not None else None

        strip_params = replace(
            base_params,
            target_h=sh,
            center_y_dec=strip_cy,
            plot_height_dec=strip_plot_h,
            ssaa_factor=base_params.ssaa_factor,
            d_rgb_buf=strip_d,
            h_rgb_buf=h_strip,
            d_iter_buf=d_iter_s,
            h_iter_buf=None,
            sync_stream=True,
            num_strips=1,
            strip_callback=None
        )
        res = render_frame(strip_params)
        if (worker is not None and worker.is_cancelled) or res is None:
            return None
        if worker is not None and hasattr(worker, 'strip_progress_updated'):
            worker.strip_progress_updated.emit(s + 1, n_strips, stage_label)

    return h_rgb_buf


class ImageRenderWorker(BaseFractalWorker):
    def __init__(self, path, target_w, target_h, max_iter, cx, cy, w, cmap_name, ssaa_factor, overlay_hud=False, **kwargs):
        super().__init__(target_w, target_h, max_iter, cmap_name, ssaa_factor=ssaa_factor, **kwargs)
        self.path = path
        self.cx = Decimal(str(cx))
        self.cy = Decimal(str(cy))
        self.w = Decimal(str(w))
        self.overlay_hud = bool(overlay_hud)

    def run(self):
        acquire_worker_slot()
        try:
            if self.is_cancelled:
                return
            out_dir = os.path.dirname(self.path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            ensure_decimal_precision(self.w)
            if self.compute_device == "GPU" and HAS_CUDA:
                cuda.select_device(0)
            t0 = time.perf_counter()
            dtype_val = np.uint16 if self.is_hdr else np.uint8

            eff_iter = compute_dynamic_max_iter(
                self.max_iter, self.w, self.dynamic_iter_mode,
                center_x_dec=self.cx, center_y_dec=self.cy,
                fractal_type=self.fractal_type, julia_cx=float(self.julia_cx), julia_cy=float(self.julia_cy),
                gen_n=self.gen_n, gen_kr=self.gen_kr, gen_ki=self.gen_ki,
                precision_mode=self.precision_mode, bbsa_tol=self.bbsa_tol, bbsa_order=self.bbsa_order,
                compute_device=self.compute_device, cpu_threads=self.cpu_threads
            )

            if self.is_cancelled:
                return

            use_strips = self.use_strip_rendering and self.num_strips > 1
            n_strips = self.num_strips if use_strips else 1

            # Full output buffer (pinned for GPU, plain ndarray for CPU)
            h_rgb_buf = (cuda.pinned_array((self.target_h, self.target_w, 3), dtype=dtype_val)
                         if (self.compute_device == "GPU" and HAS_CUDA)
                         else np.empty((self.target_h, self.target_w, 3), dtype=dtype_val))

            if use_strips:
                frame_params = RenderParameters(
                    target_w=self.target_w, target_h=self.target_h, max_iter=eff_iter,
                    center_x_dec=self.cx, center_y_dec=self.cy, plot_width_dec=self.w,
                    cmap_name=self.cmap_name, ssaa_factor=self.ssaa_factor, edge_threshold=self.edge_threshold,
                    color_scheme_id=self.color_scheme_id, precision_mode=self.precision_mode,
                    fractal_type=self.fractal_type, julia_cx=float(self.julia_cx), julia_cy=float(self.julia_cy),
                    bbsa_tol=self.bbsa_tol, bbsa_order=self.bbsa_order, glitch_mode=self.glitch_mode,
                    gen_n=self.gen_n, gen_kr=self.gen_kr, gen_ki=self.gen_ki,
                    d_rgb_buf=None, h_rgb_buf=h_rgb_buf, is_hdr=self.is_hdr,
                    compute_device=self.compute_device, cpu_threads=self.cpu_threads, palette_offset=self.palette_offset,
                    color_density=self.color_density, color_contrast=self.color_contrast,
                    cancel_token=lambda: self.is_cancelled
                )
                res = render_frame_with_strips(frame_params, self, n_strips=n_strips)
                if self.is_cancelled or res is None:
                    return
            else:
                d_rgb_buf = (cuda.device_array((self.target_h, self.target_w, 3), dtype=dtype_val)
                             if (self.compute_device == "GPU" and HAS_CUDA) else None)
                frame_params = RenderParameters(
                    target_w=self.target_w, target_h=self.target_h, max_iter=eff_iter,
                    center_x_dec=self.cx, center_y_dec=self.cy, plot_width_dec=self.w,
                    cmap_name=self.cmap_name, ssaa_factor=self.ssaa_factor, edge_threshold=self.edge_threshold,
                    color_scheme_id=self.color_scheme_id, precision_mode=self.precision_mode,
                    fractal_type=self.fractal_type, julia_cx=float(self.julia_cx), julia_cy=float(self.julia_cy),
                    bbsa_tol=self.bbsa_tol, bbsa_order=self.bbsa_order, glitch_mode=self.glitch_mode,
                    gen_n=self.gen_n, gen_kr=self.gen_kr, gen_ki=self.gen_ki,
                    d_rgb_buf=d_rgb_buf, h_rgb_buf=h_rgb_buf, is_hdr=self.is_hdr,
                    compute_device=self.compute_device, cpu_threads=self.cpu_threads, palette_offset=self.palette_offset,
                    color_density=self.color_density, color_contrast=self.color_contrast,
                    cancel_token=lambda: self.is_cancelled
                )
                res = render_frame(frame_params)
                if self.is_cancelled or res is None:
                    return

            if self.overlay_hud:
                draw_video_hud_overlay(h_rgb_buf, self.w, cx=self.cx, cy=self.cy, is_hdr=self.is_hdr, max_iter=eff_iter)
            if self.is_cancelled:
                return
            save_image_buffer(self.path, h_rgb_buf, is_hdr=self.is_hdr)
            if not self.is_cancelled:
                self.export_finished.emit(self.path, time.perf_counter() - t0)
        except Exception as e:
            if not self.is_cancelled:
                self.error.emit(str(e))
        finally:
            release_worker_slot()



class ImageSequenceRenderWorker(BaseFractalWorker):
    def __init__(self, output_dir, file_prefix, num_images, target_w, target_h, max_iter,
                 cmap_name, waypoints=None, cx=None, cy=None, start_w=None, end_w=None, overlay_hud=False,
                 resume_existing=True, **kwargs):
        super().__init__(target_w, target_h, max_iter, cmap_name, **kwargs)
        if waypoints:
            target_w_val = min(Decimal(str(w[2])) for w in waypoints)
        elif start_w is not None and end_w is not None:
            target_w_val = min(Decimal(str(start_w)), Decimal(str(end_w)))
        else:
            target_w_val = Decimal(str(end_w or start_w or 1))
        ensure_decimal_precision(target_w_val)
        self.output_dir = output_dir
        self.file_prefix = file_prefix
        self.num_images = max(1, int(num_images))
        self.overlay_hud = bool(overlay_hud)
        self.resume_existing = bool(resume_existing)

        if waypoints and len(waypoints) > 2:
            self.waypoints = [(Decimal(str(w[0])), Decimal(str(w[1])), Decimal(str(w[2]))) for w in waypoints]
            self.is_multi_waypoint = True
            self.total_segments = len(self.waypoints) - 1
            self._build_segment_arc_length_lut()
        elif waypoints and len(waypoints) == 2:
            self.is_multi_waypoint = False
            self.start_cx = Decimal(str(waypoints[0][0]))
            self.start_cy = Decimal(str(waypoints[0][1]))
            self.start_w = Decimal(str(waypoints[0][2]))
            self.end_cx = Decimal(str(waypoints[1][0]))
            self.end_cy = Decimal(str(waypoints[1][1]))
            self.end_w = Decimal(str(waypoints[1][2]))
            self.delta_cx = self.end_cx - self.start_cx
            self.delta_cy = self.end_cy - self.start_cy
            self.delta_w = self.start_w - self.end_w
            self.log10_start_w = decimal_log10(self.start_w)
            self.log10_end_w = decimal_log10(self.end_w)
            self.delta_log10_w = self.log10_end_w - self.log10_start_w
            self.delta_log_w = self.delta_log10_w * 2.3025850929940456840179914546843642
            self.has_zoom = abs(self.delta_log10_w) > 1e-9
            self.is_zoom_in = (self.start_w > self.end_w)
        elif waypoints and len(waypoints) == 1:
            self.is_multi_waypoint = False
            self.start_cx = Decimal(str(waypoints[0][0]))
            self.start_cy = Decimal(str(waypoints[0][1]))
            self.start_w = Decimal(str(start_w if start_w is not None else "4.0"))
            self.end_cx = Decimal(str(waypoints[0][0]))
            self.end_cy = Decimal(str(waypoints[0][1]))
            self.end_w = Decimal(str(waypoints[0][2]))
            self.delta_cx = self.end_cx - self.start_cx
            self.delta_cy = self.end_cy - self.start_cy
            self.delta_w = self.start_w - self.end_w
            self.log10_start_w = decimal_log10(self.start_w)
            self.log10_end_w = decimal_log10(self.end_w)
            self.delta_log10_w = self.log10_end_w - self.log10_start_w
            self.delta_log_w = self.delta_log10_w * 2.3025850929940456840179914546843642
            self.has_zoom = abs(self.delta_log10_w) > 1e-9
            self.is_zoom_in = (self.start_w > self.end_w)
        else:
            self.is_multi_waypoint = False
            self.start_cx = Decimal(str(cx if cx is not None else "0.0"))
            self.start_cy = Decimal(str(cy if cy is not None else "0.0"))
            self.start_w = Decimal(str(start_w if start_w is not None else "4.0"))
            self.end_cx = self.start_cx
            self.end_cy = self.start_cy
            self.end_w = Decimal(str(end_w if end_w is not None else self.start_w))
            self.delta_cx = self.end_cx - self.start_cx
            self.delta_cy = self.end_cy - self.start_cy
            self.delta_w = self.start_w - self.end_w
            self.log10_start_w = decimal_log10(self.start_w)
            self.log10_end_w = decimal_log10(self.end_w)
            self.delta_log10_w = self.log10_end_w - self.log10_start_w
            self.delta_log_w = self.delta_log10_w * 2.3025850929940456840179914546843642
            self.has_zoom = abs(self.delta_log10_w) > 1e-9
            self.is_zoom_in = (self.start_w > self.end_w)
        ensure_decimal_precision(target_w_val, extra_digits=100)

    def save_session_manifest(self):
        """Saves session metadata to JSON so the exact sequence can be resumed or inspected later."""
        try:
            os.makedirs(self.output_dir, exist_ok=True)
            manifest_path = os.path.join(self.output_dir, f"{self.file_prefix}_session.json")
            wps_data = []
            if hasattr(self, 'waypoints') and self.waypoints:
                wps_data = [{"center_x": str(cx), "center_y": str(cy), "plot_width": str(w)} for cx, cy, w in self.waypoints]
            elif hasattr(self, 'start_w'):
                wps_data = [
                    {"center_x": str(self.start_cx), "center_y": str(self.start_cy), "plot_width": str(self.start_w)},
                    {"center_x": str(self.end_cx), "center_y": str(self.end_cy), "plot_width": str(self.end_w)}
                ]
            
            data = {
                "file_prefix": self.file_prefix,
                "num_images": self.num_images,
                "target_w": self.target_w,
                "target_h": self.target_h,
                "ssaa_factor": self.ssaa_factor,
                "max_iter": self.max_iter,
                "cmap_name": self.cmap_name,
                "color_scheme_id": self.color_scheme_id,
                "palette_offset": self.palette_offset,
                "color_density": self.color_density,
                "color_contrast": self.color_contrast,
                "precision_mode": self.precision_mode,
                "fractal_type": self.fractal_type,
                "julia_cx": str(self.julia_cx),
                "julia_cy": str(self.julia_cy),
                "gen_n": self.gen_n,
                "gen_kr": self.gen_kr,
                "gen_ki": self.gen_ki,
                "bbsa_tol": self.bbsa_tol,
                "bbsa_order": self.bbsa_order,
                "glitch_mode": self.glitch_mode,
                "dynamic_iter_mode": self.dynamic_iter_mode,
                "edge_threshold": self.edge_threshold,
                "is_hdr": self.is_hdr,
                "overlay_hud": self.overlay_hud,
                "waypoints": wps_data
            }
            with open(manifest_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4)
        except Exception:
            pass

    def _build_segment_arc_length_lut(self):
        """Precomputes scale-space optical arc lengths for each segment to ensure uniform speed."""
        min_w = min(wp[2] for wp in self.waypoints)
        ensure_decimal_precision(min_w, extra_digits=100)
        n_pts = len(self.waypoints)
        self.seg_arc_lengths = []
        cum = 0.0
        self.cum_arc_lengths = [0.0]

        for k in range(n_pts - 1):
            cx0, cy0, w0 = self.waypoints[k]
            cx1, cy1, w1 = self.waypoints[k + 1]
            log10_0 = decimal_log10(w0)
            log10_1 = decimal_log10(w1)
            d_log_w = (log10_1 - log10_0) * 2.3025850929940456840179914546843642
            
            min_w = min(w0, w1)
            max_w = max(w0, w1)
            if max_w > Decimal("0"):
                ensure_decimal_precision(min_w if min_w > Decimal("0") else max_w, extra_digits=50)
                try:
                    dx_rel = float((cx1 - cx0) / max_w)
                    dy_rel = float((cy1 - cy0) / max_w)
                except (OverflowError, decimal.DecimalException):
                    dx_rel = 1e6 if cx1 > cx0 else (-1e6 if cx1 < cx0 else 0.0)
                    dy_rel = 1e6 if cy1 > cy0 else (-1e6 if cy1 < cy0 else 0.0)
                if not math.isfinite(dx_rel) or abs(dx_rel) > 1e6:
                    dx_rel = 1e6 if cx1 > cx0 else (-1e6 if cx1 < cx0 else 0.0)
                if not math.isfinite(dy_rel) or abs(dy_rel) > 1e6:
                    dy_rel = 1e6 if cy1 > cy0 else (-1e6 if cy1 < cy0 else 0.0)
            else:
                dx_rel = 0.0
                dy_rel = 0.0
            d_pan = math.hypot(dx_rel, dy_rel)

            ds = math.hypot(d_log_w, d_pan)
            ds = max(1e-6, ds)
            self.seg_arc_lengths.append(ds)
            cum += ds
            self.cum_arc_lengths.append(cum)

        total_len = max(1e-9, self.cum_arc_lengths[-1])
        self.norm_seg_arcs = [c / total_len for c in self.cum_arc_lengths]

    def run(self):
        acquire_worker_slot()
        writer_queue = queue.Queue(maxsize=4)
        free_buffers = queue.Queue()
        writer_err = []
        saver_thread = None
        pending_frames = deque()

        def disk_saver():
            try:
                while True:
                    item = writer_queue.get()
                    if item is None:
                        writer_queue.task_done()
                        break
                    full_path, buf, is_hdr = item
                    save_image_buffer(full_path, buf, is_hdr)
                    free_buffers.put(buf)
                    writer_queue.task_done()
            except Exception as ex:
                writer_err.append(str(ex))

        try:
            os.makedirs(self.output_dir, exist_ok=True)
            if hasattr(self, 'waypoints') and self.waypoints:
                min_w = min(wp[2] for wp in self.waypoints)
            elif hasattr(self, 'start_w') and hasattr(self, 'end_w') and self.start_w is not None and self.end_w is not None:
                min_w = min(self.start_w, self.end_w)
            else:
                min_w = getattr(self, 'end_w', getattr(self, 'start_w', Decimal("1.0")))
            ensure_decimal_precision(min_w, extra_digits=100)
            self.save_session_manifest()

            if self.compute_device == "GPU" and HAS_CUDA:
                cuda.select_device(0)
            t0 = time.perf_counter()
            dtype_val = np.uint16 if self.is_hdr else np.uint8
            streams = [cuda.stream(), cuda.stream()] if (self.compute_device == "GPU" and HAS_CUDA) else [0, 0]

            use_strips = self.use_strip_rendering and self.num_strips > 1
            n_strips = max(1, min(int(self.num_strips), int(self.target_h))) if use_strips else 1
            strip_h_base = self.target_h // n_strips
            remainder = self.target_h % n_strips
            max_strip_h = strip_h_base + (1 if remainder else 0)
            use_gpu = (self.compute_device == "GPU" and HAS_CUDA)

            d_strip_buf = (cuda.device_array((max_strip_h, self.target_w, 3), dtype=dtype_val)
                           if (use_strips and use_gpu) else None)
            d_iter_strip = (cuda.device_array((max_strip_h, self.target_w), dtype=np.float32)
                            if (use_strips and use_gpu) else None)
            d_rgb_bufs = ([cuda.device_array((self.target_h, self.target_w, 3), dtype=dtype_val) for _ in range(2)]
                          if (not use_strips and use_gpu) else [None, None])
            
            for _ in range(4):
                buf = cuda.pinned_array((self.target_h, self.target_w, 3), dtype=dtype_val) if (self.compute_device == "GPU" and HAS_CUDA) else np.empty((self.target_h, self.target_w, 3), dtype=dtype_val)
                free_buffers.put(buf)

            saver_thread = threading.Thread(target=disk_saver, daemon=True)
            saver_thread.start()

            recent_times = deque(maxlen=100)
            pad_digits = max(4, len(str(self.num_images)))
            use_async = (self.compute_device == "GPU" and HAS_CUDA)
            last_completion_time = [time.perf_counter()]
            rendered_count = 0

            try:
                existing_files = set(os.listdir(self.output_dir))
            except Exception:
                existing_files = set()

            def process_completed_image(job):
                f_idx, f_t0, f_w, f_cx, f_cy, f_iter, f_buf, f_fname, f_stream = job
                if f_stream != 0 and HAS_CUDA:
                    f_stream.synchronize()
                if self.overlay_hud:
                    draw_video_hud_overlay(f_buf, f_w, cx=f_cx, cy=f_cy, is_hdr=self.is_hdr, max_iter=f_iter)
                if self.preview_hud:
                    self.preview_updated.emit(downsample_to_preview_256x144(f_buf, is_hdr=self.is_hdr))
                while not self.is_cancelled and not writer_err:
                    try:
                        writer_queue.put((os.path.join(self.output_dir, f_fname), f_buf, self.is_hdr), timeout=0.2)
                        break
                    except queue.Full:
                        continue
                now = time.perf_counter()
                elapsed = max(1e-6, now - last_completion_time[0])
                last_completion_time[0] = now
                recent_times.append(elapsed)
                self.progress_updated.emit(f_idx + 1, self.num_images, 1.0 / elapsed, len(recent_times) / max(1e-6, sum(recent_times)))
                if self.use_strip_rendering:
                    self.strip_progress_updated.emit(0, self.num_strips, "")

            for idx in range(self.num_images):
                if self.is_cancelled or writer_err:
                    break
                frame_t0 = time.perf_counter()

                if self.is_multi_waypoint:
                    tau = float(idx) / max(1.0, float(self.num_images - 1))
                    n_segs = self.total_segments
                    
                    seg_idx = 0
                    for s in range(n_segs):
                        if self.norm_seg_arcs[s] <= tau <= self.norm_seg_arcs[s + 1]:
                            seg_idx = s
                            break
                        if s == n_segs - 1:
                            seg_idx = s

                    s_start = self.norm_seg_arcs[seg_idx]
                    s_end = self.norm_seg_arcs[seg_idx + 1]
                    seg_span = max(1e-9, s_end - s_start)
                    t_local = max(0.0, min(1.0, (tau - s_start) / seg_span))
                    t_dec = Decimal(str(t_local))

                    k0_cx, k0_cy, k0_w = self.waypoints[seg_idx]
                    k1_cx, k1_cy, k1_w = self.waypoints[seg_idx + 1]
                    delta_cx = k1_cx - k0_cx
                    delta_cy = k1_cy - k0_cy
                    log10_0 = decimal_log10(k0_w)
                    log10_1 = decimal_log10(k1_w)
                    delta_log10 = log10_1 - log10_0

                    if abs(delta_log10) > 1e-9 and (k0_w != k1_w):
                        if t_local <= 0.0:
                            current_w = k0_w
                        elif t_local >= 1.0:
                            current_w = k1_w
                        else:
                            current_w = decimal_interpolate_scale(k0_w, k1_w, t_local, log10_0, delta_log10)

                        ensure_decimal_precision(current_w, extra_digits=100)
                        if k0_w > k1_w:
                            denom = k0_w - k1_w
                            ratio = (current_w - k1_w) / denom if denom != Decimal(0) else Decimal(0)
                            current_cx = k1_cx - ratio * delta_cx
                            current_cy = k1_cy - ratio * delta_cy
                        else:
                            denom = k1_w - k0_w
                            ratio = (current_w - k0_w) / denom if denom != Decimal(0) else Decimal(0)
                            current_cx = k0_cx + ratio * delta_cx
                            current_cy = k0_cy + ratio * delta_cy
                    else:
                        current_w = k0_w
                        ensure_decimal_precision(current_w, extra_digits=100)
                        t_dec = Decimal(str(t_local))
                        current_cx = k0_cx + t_dec * delta_cx
                        current_cy = k0_cy + t_dec * delta_cy
                else:
                    tau = float(idx) / max(1.0, float(self.num_images - 1))
                    if self.has_zoom and self.delta_w != Decimal(0):
                        if tau <= 0.0:
                            current_w = self.start_w
                        elif tau >= 1.0:
                            current_w = self.end_w
                        else:
                            current_w = decimal_interpolate_scale(self.start_w, self.end_w, tau, self.log10_start_w, self.delta_log10_w)

                        ensure_decimal_precision(current_w, extra_digits=100)
                        if self.is_zoom_in:
                            denom = self.start_w - self.end_w
                            ratio = (current_w - self.end_w) / denom if denom != Decimal(0) else Decimal(0)
                            current_cx = self.end_cx - ratio * self.delta_cx
                            current_cy = self.end_cy - ratio * self.delta_cy
                        else:
                            denom = self.end_w - self.start_w
                            ratio = (current_w - self.start_w) / denom if denom != Decimal(0) else Decimal(0)
                            current_cx = self.start_cx + ratio * self.delta_cx
                            current_cy = self.start_cy + ratio * self.delta_cy
                    else:
                        current_w = self.start_w
                        ensure_decimal_precision(current_w, extra_digits=100)
                        t_dec = Decimal(str(tau))
                        current_cx = self.start_cx + t_dec * self.delta_cx
                        current_cy = self.start_cy + t_dec * self.delta_cy

                hdr_tag = "_16bitHDR" if self.is_hdr else ""
                file_name = (f"{self.file_prefix}_{idx+1:0{pad_digits}d}_{self.target_w}x{self.target_h}_"
                    f"{self.ssaa_factor}xSSAA{hdr_tag}_"
                    f"{Decimal(str(current_cx)):.6e}_{Decimal(str(current_cy)):.6e}_{Decimal(str(current_w)):.6e}.png"
                )

                # Skip frame if resume is enabled and complete matching image already exists on disk
                if self.resume_existing:
                    target_prefix = f"{self.file_prefix}_{idx+1:0{pad_digits}d}_"
                    res_hdr_tag = f"_{self.target_w}x{self.target_h}_{self.ssaa_factor}xSSAA{hdr_tag}_"
                    matched_file = None
                    if file_name in existing_files:
                        matched_file = file_name
                    else:
                        for ef in existing_files:
                            if ef.startswith(target_prefix) and res_hdr_tag in ef and ef.endswith(".png"):
                                matched_file = ef
                                break
                    if matched_file:
                        full_match_path = os.path.join(self.output_dir, matched_file)
                        is_valid_png = False
                        try:
                            if os.path.exists(full_match_path) and os.path.getsize(full_match_path) > 1024:
                                with open(full_match_path, "rb") as fp:
                                    head = fp.read(8)
                                    fp.seek(-12, os.SEEK_END)
                                    tail = fp.read(12)
                                    is_valid_png = (head == b'\x89PNG\r\n\x1a\n' and tail == b'\x00\x00\x00\x00IEND\xaeB`\x82')
                        except Exception:
                            is_valid_png = False
                        if is_valid_png:
                            while pending_frames and not self.is_cancelled and not writer_err:
                                process_completed_image(pending_frames.popleft())
                            self.progress_updated.emit(idx + 1, self.num_images, 0.0, 0.0)
                            continue

                slot = rendered_count % 2
                stream = streams[slot]

                eff_iter = compute_dynamic_max_iter(
                    self.max_iter, current_w, self.dynamic_iter_mode,
                    center_x_dec=current_cx, center_y_dec=current_cy,
                    fractal_type=self.fractal_type, julia_cx=float(self.julia_cx), julia_cy=float(self.julia_cy),
                    gen_n=self.gen_n, gen_kr=self.gen_kr, gen_ki=self.gen_ki,
                    precision_mode=self.precision_mode, bbsa_tol=self.bbsa_tol, bbsa_order=self.bbsa_order,
                    compute_device=self.compute_device, cpu_threads=self.cpu_threads
                )
                
                h_buf = None
                while not self.is_cancelled and not writer_err:
                    try:
                        h_buf = free_buffers.get(timeout=0.1)
                        break
                    except queue.Empty:
                        continue

                if self.is_cancelled or writer_err or h_buf is None:
                    break

                frame_params = RenderParameters(
                    target_w=self.target_w, target_h=self.target_h, max_iter=eff_iter,
                    center_x_dec=current_cx, center_y_dec=current_cy, plot_width_dec=current_w,
                    cmap_name=self.cmap_name, ssaa_factor=self.ssaa_factor, edge_threshold=self.edge_threshold,
                    color_scheme_id=self.color_scheme_id, precision_mode=self.precision_mode,
                    fractal_type=self.fractal_type, julia_cx=float(self.julia_cx), julia_cy=float(self.julia_cy),
                    bbsa_tol=self.bbsa_tol, bbsa_order=self.bbsa_order, glitch_mode=self.glitch_mode,
                    gen_n=self.gen_n, gen_kr=self.gen_kr, gen_ki=self.gen_ki,
                    d_rgb_buf=d_rgb_bufs[slot], h_rgb_buf=h_buf, stream=stream,
                    is_hdr=self.is_hdr, compute_device=self.compute_device, cpu_threads=self.cpu_threads,
                    palette_offset=self.palette_offset,
                    color_density=self.color_density, color_contrast=self.color_contrast,
                    sync_stream=(not use_async),
                    cancel_token=lambda: self.is_cancelled,
                    allow_candidate_probes=False
                )
                if use_strips:
                    res = render_frame_with_strips(
                        frame_params, self, n_strips=n_strips,
                        d_strip_buf=d_strip_buf, d_iter_strip=d_iter_strip
                    )
                else:
                    res = render_frame(frame_params)
                if self.is_cancelled or res is None:
                    free_buffers.put(h_buf)
                    break

                rendered_count += 1
                pending_frames.append((idx, frame_t0, current_w, current_cx, current_cy, eff_iter, h_buf, file_name, stream))

                if use_strips:
                    process_completed_image(pending_frames.popleft())
                elif len(pending_frames) >= 2:
                    process_completed_image(pending_frames.popleft())

            # Drain remaining in-flight images
            while pending_frames and not self.is_cancelled and not writer_err:
                process_completed_image(pending_frames.popleft())

            while pending_frames:
                _, _, _, _, _, _, _, _, f_stream = pending_frames.popleft()
                if f_stream != 0 and HAS_CUDA:
                    try:
                        f_stream.synchronize()
                    except Exception:
                        pass

            if not self.is_cancelled and not writer_err:
                while not writer_err and saver_thread.is_alive():
                    try:
                        writer_queue.put(None, timeout=0.2)
                        break
                    except queue.Full:
                        continue
                saver_thread.join(timeout=10.0)
            else:
                safe_queue_drain_and_terminate(writer_queue)
                saver_thread.join(timeout=5.0)

            if self.is_cancelled:
                return
            if writer_err:
                raise RuntimeError(writer_err[0])
            self.export_finished.emit(self.output_dir, time.perf_counter() - t0)
        except Exception as e:
            while pending_frames:
                _, _, _, _, _, _, _, _, f_stream = pending_frames.popleft()
                if f_stream != 0 and HAS_CUDA:
                    try:
                        f_stream.synchronize()
                    except Exception:
                        pass
            safe_queue_drain_and_terminate(writer_queue)
            if saver_thread is not None and saver_thread.is_alive():
                saver_thread.join(timeout=5.0)
            self.error.emit(str(e))
        finally:
            release_worker_slot()


class MosaicRenderWorker(BaseFractalWorker):
    def __init__(self, output_dir, file_prefix, grid_n, target_w, target_h, max_iter,
                 canvas_cx, canvas_cy, plot_width,
                 cmap_name, auto_stitch=True, delete_tiles_after_stitch=True, overlay_hud=False, **kwargs):
        super().__init__(target_w, target_h, max_iter, cmap_name, **kwargs)
        self.output_dir = output_dir
        self.file_prefix = file_prefix
        self.grid_n = grid_n
        self.canvas_cx = Decimal(str(canvas_cx))
        self.canvas_cy = Decimal(str(canvas_cy))
        self.plot_width = Decimal(str(plot_width))
        self.auto_stitch = auto_stitch
        self.delete_tiles_after_stitch = delete_tiles_after_stitch
        self.overlay_hud = bool(overlay_hud)

    def run(self):
        acquire_worker_slot()
        writer_queue = queue.Queue(maxsize=4)
        free_buffers = queue.Queue()
        writer_err = []
        saver_thread = None

        def tile_disk_saver():
            try:
                while True:
                    item = writer_queue.get()
                    if item is None:
                        writer_queue.task_done()
                        break
                    full_path, buf, is_hdr, should_save = item
                    if should_save:
                        save_image_buffer(full_path, buf, is_hdr)
                    free_buffers.put(buf)
                    writer_queue.task_done()
            except Exception as ex:
                writer_err.append(str(ex))

        try:
            os.makedirs(self.output_dir, exist_ok=True)
            ensure_decimal_precision(self.plot_width)
            if self.compute_device == "GPU" and HAS_CUDA:
                cuda.select_device(0)
            t0 = time.perf_counter()
            total_tiles = self.grid_n * self.grid_n
            total_stitched_w, total_stitched_h = self.target_w * self.grid_n, self.target_h * self.grid_n
            tile_aspect = Decimal(total_stitched_h) / Decimal(total_stitched_w)
            total_plot_h = self.plot_width * tile_aspect
            global_dx = self.plot_width / Decimal(max(1, total_stitched_w - 1))
            global_dy = total_plot_h / Decimal(max(1, total_stitched_h - 1))
            tile_plot_w = Decimal(max(0, self.target_w - 1)) * global_dx
            tile_plot_h = Decimal(max(0, self.target_h - 1)) * global_dy
            x_min_total = self.canvas_cx - (self.plot_width / Decimal(2))
            y_max_total = self.canvas_cy + (total_plot_h / Decimal(2))

            eff_iter = compute_dynamic_max_iter(
                self.max_iter, self.plot_width, self.dynamic_iter_mode,
                center_x_dec=self.canvas_cx, center_y_dec=self.canvas_cy,
                fractal_type=self.fractal_type, julia_cx=float(self.julia_cx), julia_cy=float(self.julia_cy),
                gen_n=self.gen_n, gen_kr=self.gen_kr, gen_ki=self.gen_ki,
                precision_mode=self.precision_mode, bbsa_tol=self.bbsa_tol, bbsa_order=self.bbsa_order,
                compute_device=self.compute_device, cpu_threads=self.cpu_threads
            )

            dtype_val = np.uint16 if self.is_hdr else np.uint8
            master_rgb = None
            stitch_oom_fallback = False
            if self.auto_stitch:
                try:
                    master_rgb = np.zeros((total_stitched_h, total_stitched_w, 3), dtype=dtype_val)
                except MemoryError:
                    master_rgb = None
                    stitch_oom_fallback = True

            streams = [cuda.stream(), cuda.stream()] if (self.compute_device == "GPU" and HAS_CUDA) else [0, 0]

            use_strips = self.use_strip_rendering and self.num_strips > 1
            n_strips = max(1, min(int(self.num_strips), int(self.target_h))) if use_strips else 1
            strip_h_base = self.target_h // n_strips
            remainder = self.target_h % n_strips
            max_strip_h = strip_h_base + (1 if remainder else 0)
            use_gpu = (self.compute_device == "GPU" and HAS_CUDA)

            d_strip_buf = (cuda.device_array((max_strip_h, self.target_w, 3), dtype=dtype_val)
                           if (use_strips and use_gpu) else None)
            d_iter_strip = (cuda.device_array((max_strip_h, self.target_w), dtype=np.float32)
                            if (use_strips and use_gpu) else None)
            d_rgb_bufs = ([cuda.device_array((self.target_h, self.target_w, 3), dtype=dtype_val) for _ in range(2)]
                          if (not use_strips and use_gpu) else [None, None])

            for _ in range(4):
                buf = cuda.pinned_array((self.target_h, self.target_w, 3), dtype=dtype_val) if (self.compute_device == "GPU" and HAS_CUDA) else np.empty((self.target_h, self.target_w, 3), dtype=dtype_val)
                free_buffers.put(buf)

            saver_thread = threading.Thread(target=tile_disk_saver, daemon=True)
            saver_thread.start()

            recent_times, tile_index = deque(maxlen=100), 0
            hdr_tag = "_16bitHDR" if self.is_hdr else ""
            base_name = (f"{self.file_prefix}_{self.target_w}x{self.target_h}_"
                f"{self.ssaa_factor}xSSAA{hdr_tag}_"
                f"{Decimal(str(self.canvas_cx)):.6e}_{Decimal(str(self.canvas_cy)):.6e}_{Decimal(str(self.plot_width)):.6e}"
            )
            should_save_individual_tile = not (self.auto_stitch and self.delete_tiles_after_stitch and (master_rgb is not None))
            half_w_steps = Decimal(max(0, self.target_w - 1)) / Decimal(2)
            half_h_steps = Decimal(max(0, self.target_h - 1)) / Decimal(2)

            for row in range(self.grid_n):
                if self.is_cancelled or writer_err:
                    break
                tile_cy = y_max_total - (Decimal(row * self.target_h) + half_h_steps) * global_dy
                for col in range(self.grid_n):
                    if self.is_cancelled or writer_err:
                        break
                    tile_t0 = time.perf_counter()
                    tile_cx = x_min_total + (Decimal(col * self.target_w) + half_w_steps) * global_dx
                    full_path = os.path.join(self.output_dir, f"{base_name}_r{row+1:02d}_c{col+1:02d}.png")

                    slot = tile_index % 2
                    stream = streams[slot]
                    d_buf = d_rgb_bufs[slot]
                    h_buf = None
                    while not self.is_cancelled and not writer_err:
                        try:
                            h_buf = free_buffers.get(timeout=0.1)
                            break
                        except queue.Empty:
                            continue

                    if self.is_cancelled or writer_err or h_buf is None:
                        break

                    tile_params = RenderParameters(
                        target_w=self.target_w, target_h=self.target_h, max_iter=eff_iter,
                        center_x_dec=tile_cx, center_y_dec=tile_cy, plot_width_dec=tile_plot_w,
                        plot_height_dec=tile_plot_h,
                        cmap_name=self.cmap_name, ssaa_factor=self.ssaa_factor, edge_threshold=self.edge_threshold,
                        color_scheme_id=self.color_scheme_id, precision_mode=self.precision_mode,
                        fractal_type=self.fractal_type, julia_cx=float(self.julia_cx), julia_cy=float(self.julia_cy),
                        bbsa_tol=self.bbsa_tol, bbsa_order=self.bbsa_order, glitch_mode=self.glitch_mode,
                        gen_n=self.gen_n, gen_kr=self.gen_kr, gen_ki=self.gen_ki,
                        d_rgb_buf=d_buf, h_rgb_buf=h_buf, stream=stream, is_hdr=self.is_hdr,
                        compute_device=self.compute_device, cpu_threads=self.cpu_threads, palette_offset=self.palette_offset,
                        color_density=self.color_density, color_contrast=self.color_contrast,
                        cancel_token=lambda: self.is_cancelled
                    )
                    if use_strips:
                        res = render_frame_with_strips(
                            tile_params, self, n_strips=n_strips,
                            d_strip_buf=d_strip_buf, d_iter_strip=d_iter_strip
                        )
                    else:
                        res = render_frame(tile_params)
                    if self.is_cancelled or res is None:
                        free_buffers.put(h_buf)
                        break

                    if master_rgb is not None:
                        r0, c0 = row * self.target_h, col * self.target_w
                        master_rgb[r0:r0 + self.target_h, c0:c0 + self.target_w] = h_buf

                    if self.overlay_hud:
                        draw_video_hud_overlay(h_buf, tile_plot_w, cx=tile_cx, cy=tile_cy, is_hdr=self.is_hdr, max_iter=eff_iter)

                    if self.preview_hud:
                        self.preview_updated.emit(downsample_to_preview_256x144(h_buf, is_hdr=self.is_hdr))

                    while not self.is_cancelled and not writer_err:
                        try:
                            writer_queue.put((full_path, h_buf, self.is_hdr, should_save_individual_tile), timeout=0.2)
                            break
                        except queue.Full:
                            continue

                    tile_index += 1
                    tile_elapsed = time.perf_counter() - tile_t0
                    recent_times.append(tile_elapsed)
                    self.progress_updated.emit(tile_index, total_tiles, 1.0 / max(1e-6, tile_elapsed), len(recent_times) / max(1e-6, sum(recent_times)))
                    if self.use_strip_rendering:
                        self.strip_progress_updated.emit(0, self.num_strips, "")

            if not self.is_cancelled and not writer_err:
                while not writer_err and saver_thread.is_alive():
                    try:
                        writer_queue.put(None, timeout=0.2)
                        break
                    except queue.Full:
                        continue
                saver_thread.join(timeout=10.0)
            else:
                safe_queue_drain_and_terminate(writer_queue)
                saver_thread.join(timeout=5.0)

            if self.is_cancelled:
                return
            if writer_err:
                raise RuntimeError(writer_err[0])

            if master_rgb is not None:
                if self.overlay_hud:
                    draw_video_hud_overlay(master_rgb, self.plot_width, cx=self.canvas_cx, cy=self.canvas_cy, is_hdr=self.is_hdr, max_iter=eff_iter)
                master_file_name = (
                    f"{self.file_prefix}_STITCHED_FULL_{total_stitched_w}x{total_stitched_h}_"
                    f"{self.ssaa_factor}xSSAA{hdr_tag}_"
                    f"{Decimal(str(self.canvas_cx)):.6e}_{Decimal(str(self.canvas_cy)):.6e}_{Decimal(str(self.plot_width)):.6e}.png"
                )
                master_path = os.path.join(self.output_dir, master_file_name)
                save_image_buffer(master_path, master_rgb, self.is_hdr)

            if stitch_oom_fallback:
                self.error.emit("Insufficient RAM to stitch full mosaic in memory; individual tiles were saved cleanly to disk.")
            else:
                self.export_finished.emit(self.output_dir, time.perf_counter() - t0)
        except Exception as e:
            safe_queue_drain_and_terminate(writer_queue)
            if saver_thread is not None and saver_thread.is_alive():
                saver_thread.join(timeout=5.0)
            self.error.emit(str(e))
        finally:
            release_worker_slot()


class GeneralMandelbrotMorphImageWorker(BaseFractalWorker):
    """Morphs General Mandelbrot k-parameter across a sequence of high-resolution images."""
    def __init__(self, output_dir, file_prefix, num_images, target_w, target_h, max_iter,
                 cmap_name, cx, cy, w, start_kr, end_kr, start_ki, end_ki, gen_n,
                 overlay_hud=False, **kwargs):
        super().__init__(target_w, target_h, max_iter, cmap_name, **kwargs)
        self.output_dir = output_dir
        self.file_prefix = file_prefix
        self.num_images = max(1, int(num_images))
        self.cx = Decimal(str(cx))
        self.cy = Decimal(str(cy))
        self.w = Decimal(str(w))
        self.start_kr = float(start_kr)
        self.end_kr = float(end_kr)
        self.start_ki = float(start_ki)
        self.end_ki = float(end_ki)
        self.gen_n = int(gen_n)
        self.overlay_hud = bool(overlay_hud)

    def run(self):
        acquire_worker_slot()
        writer_queue = queue.Queue(maxsize=4)
        free_buffers = queue.Queue()
        writer_err = []
        saver_thread = None

        def disk_saver():
            try:
                while True:
                    item = writer_queue.get()
                    if item is None:
                        writer_queue.task_done()
                        break
                    full_path, buf, is_hdr = item
                    save_image_buffer(full_path, buf, is_hdr)
                    free_buffers.put(buf)
                    writer_queue.task_done()
            except Exception as ex:
                writer_err.append(str(ex))

        try:
            os.makedirs(self.output_dir, exist_ok=True)
            ensure_decimal_precision(self.w)
            if self.compute_device == "GPU" and HAS_CUDA:
                cuda.select_device(0)
            t0 = time.perf_counter()
            dtype_val = np.uint16 if self.is_hdr else np.uint8

            use_strips = self.use_strip_rendering and self.num_strips > 1
            n_strips = max(1, min(int(self.num_strips), int(self.target_h))) if use_strips else 1
            strip_h_base = self.target_h // n_strips
            remainder = self.target_h % n_strips
            max_strip_h = strip_h_base + (1 if remainder else 0)
            use_gpu = (self.compute_device == "GPU" and HAS_CUDA)

            d_strip_buf = (cuda.device_array((max_strip_h, self.target_w, 3), dtype=dtype_val)
                           if (use_strips and use_gpu) else None)
            d_iter_strip = (cuda.device_array((max_strip_h, self.target_w), dtype=np.float32)
                            if (use_strips and use_gpu) else None)
            d_rgb_buf = (cuda.device_array((self.target_h, self.target_w, 3), dtype=dtype_val)
                         if (not use_strips and use_gpu) else None)

            for _ in range(3):
                buf = cuda.pinned_array((self.target_h, self.target_w, 3), dtype=dtype_val) if (self.compute_device == "GPU" and HAS_CUDA) else np.empty((self.target_h, self.target_w, 3), dtype=dtype_val)
                free_buffers.put(buf)

            saver_thread = threading.Thread(target=disk_saver, daemon=True)
            saver_thread.start()

            recent_times = deque(maxlen=100)
            pad_digits = max(4, len(str(self.num_images)))

            for idx in range(self.num_images):
                if self.is_cancelled or writer_err:
                    break
                frame_t0 = time.perf_counter()
                t = float(idx) / max(1.0, float(self.num_images - 1))

                cur_kr = self.start_kr + t * (self.end_kr - self.start_kr)
                cur_ki = self.start_ki + t * (self.end_ki - self.start_ki)

                eff_iter = compute_dynamic_max_iter(
                    self.max_iter, self.w, self.dynamic_iter_mode,
                    center_x_dec=self.cx, center_y_dec=self.cy,
                    fractal_type=4, julia_cx=float(self.julia_cx), julia_cy=float(self.julia_cy),
                    gen_n=self.gen_n, gen_kr=cur_kr, gen_ki=cur_ki,
                    precision_mode=self.precision_mode, bbsa_tol=self.bbsa_tol, bbsa_order=self.bbsa_order,
                    compute_device=self.compute_device, cpu_threads=self.cpu_threads
                )
                hdr_tag = "_16bitHDR" if self.is_hdr else ""
                file_name = (
                    f"{self.file_prefix}_{idx+1:0{pad_digits}d}_{self.target_w}x{self.target_h}_"
                    f"{self.ssaa_factor}xSSAA{hdr_tag}_"
                    f"kr{cur_kr:+.4f}_ki{cur_ki:+.4f}_n{self.gen_n}.png"
                )

                h_buf = None
                while not self.is_cancelled and not writer_err:
                    try:
                        h_buf = free_buffers.get(timeout=0.1)
                        break
                    except queue.Empty:
                        continue

                if self.is_cancelled or writer_err or h_buf is None:
                    break

                frame_params = RenderParameters(
                    target_w=self.target_w, target_h=self.target_h, max_iter=eff_iter,
                    center_x_dec=self.cx, center_y_dec=self.cy, plot_width_dec=self.w,
                    cmap_name=self.cmap_name, ssaa_factor=self.ssaa_factor, edge_threshold=self.edge_threshold,
                    color_scheme_id=self.color_scheme_id, precision_mode=self.precision_mode,
                    fractal_type=4, julia_cx=float(self.julia_cx), julia_cy=float(self.julia_cy),
                    bbsa_tol=self.bbsa_tol, bbsa_order=self.bbsa_order, glitch_mode=self.glitch_mode,
                    gen_n=self.gen_n, gen_kr=cur_kr, gen_ki=cur_ki,
                    d_rgb_buf=d_rgb_buf, h_rgb_buf=h_buf, is_hdr=self.is_hdr,
                    compute_device=self.compute_device, cpu_threads=self.cpu_threads, palette_offset=self.palette_offset,
                    color_density=self.color_density, color_contrast=self.color_contrast,
                    cancel_token=lambda: self.is_cancelled
                )
                if use_strips:
                    res = render_frame_with_strips(
                        frame_params, self, n_strips=n_strips,
                        d_strip_buf=d_strip_buf, d_iter_strip=d_iter_strip
                    )
                else:
                    res = render_frame(frame_params)
                if self.is_cancelled or res is None:
                    free_buffers.put(h_buf)
                    break
                if self.overlay_hud:
                    draw_video_hud_overlay(h_buf, self.w, cx=self.cx, cy=self.cy, is_hdr=self.is_hdr, max_iter=eff_iter)
                if self.preview_hud:
                    self.preview_updated.emit(downsample_to_preview_256x144(h_buf, is_hdr=self.is_hdr))
                while not self.is_cancelled and not writer_err:
                    try:
                        writer_queue.put((os.path.join(self.output_dir, file_name), h_buf, self.is_hdr), timeout=0.2)
                        break
                    except queue.Full:
                        continue
                elapsed = time.perf_counter() - frame_t0
                recent_times.append(elapsed)
                self.progress_updated.emit(idx + 1, self.num_images, 1.0 / max(1e-6, elapsed), len(recent_times) / max(1e-6, sum(recent_times)))
                if self.use_strip_rendering:
                    self.strip_progress_updated.emit(0, self.num_strips, "")

            if not self.is_cancelled and not writer_err:
                while not writer_err and saver_thread.is_alive():
                    try:
                        writer_queue.put(None, timeout=0.2)
                        break
                    except queue.Full:
                        continue
                saver_thread.join(timeout=10.0)
            else:
                safe_queue_drain_and_terminate(writer_queue)
                saver_thread.join(timeout=5.0)

            if self.is_cancelled:
                return
            if writer_err:
                raise RuntimeError(writer_err[0])
            self.export_finished.emit(self.output_dir, time.perf_counter() - t0)
        except Exception as e:
            safe_queue_drain_and_terminate(writer_queue)
            if saver_thread is not None and saver_thread.is_alive():
                saver_thread.join(timeout=5.0)
            self.error.emit(str(e))
        finally:
            release_worker_slot()