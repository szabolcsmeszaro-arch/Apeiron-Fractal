import math
from decimal import Decimal, getcontext
import decimal
import numpy as np

from config import decimal_log10, decimal_interpolate_scale, ensure_decimal_precision
from workers.base import BaseVideoRenderWorker


class UnifiedVideoRenderWorker(BaseVideoRenderWorker):
    """Interpolates waypoint paths using scale-space parameterization for constant optical speed without drift."""
    def __init__(self, output_path, target_w, target_h, fps, bitrate_kbps, duration_sec,
                 waypoints, max_iter, cmap_name, rate_control="crf", crf=16, **kwargs):
        if len(waypoints) < 2:
            raise ValueError("At least 2 waypoints are required.")
        super().__init__(output_path, target_w, target_h, fps, bitrate_kbps, duration_sec, max_iter, cmap_name,
                         rate_control=rate_control, crf=crf, **kwargs)
        self.waypoints = [(Decimal(str(wp[0])), Decimal(str(wp[1])), Decimal(str(wp[2]))) for wp in waypoints]
        ensure_decimal_precision(min(wp[2] for wp in self.waypoints), extra_digits=100)
        self.is_simple_zoom = (len(self.waypoints) == 2)
        if self.is_simple_zoom:
            self.start_cx, self.start_cy, self.start_w = self.waypoints[0]
            self.end_cx, self.end_cy, self.end_w = self.waypoints[1]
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
            self.total_segments = len(self.waypoints) - 1
            self._build_segment_arc_length_lut()

    def _build_segment_arc_length_lut(self):
        """Precomputes scale-space optical arc lengths for each segment to ensure uniform speed."""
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
            
            # Scale-relative displacement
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

    def get_frame_state(self, i, total_frames):
        tau = float(i) / max(1.0, float(total_frames - 1))
        if self.is_simple_zoom:
            if self.has_zoom and self.delta_w != Decimal(0):
                if tau <= 0.0:
                    cur_w = self.start_w
                elif tau >= 1.0:
                    cur_w = self.end_w
                else:
                    cur_w = decimal_interpolate_scale(self.start_w, self.end_w, tau, self.log10_start_w, self.delta_log10_w)

                ensure_decimal_precision(cur_w, extra_digits=100)
                if self.is_zoom_in:
                    # Numerically stable focal tracking for zoom-in (zero catastrophic cancellation)
                    denom = self.start_w - self.end_w
                    ratio = (cur_w - self.end_w) / denom if denom != Decimal(0) else Decimal(0)
                    cur_cx = self.end_cx - ratio * self.delta_cx
                    cur_cy = self.end_cy - ratio * self.delta_cy
                else:
                    # Numerically stable focal tracking for zoom-out
                    denom = self.end_w - self.start_w
                    ratio = (cur_w - self.start_w) / denom if denom != Decimal(0) else Decimal(0)
                    cur_cx = self.start_cx + ratio * self.delta_cx
                    cur_cy = self.start_cy + ratio * self.delta_cy
            else:
                cur_w = self.start_w
                ensure_decimal_precision(cur_w, extra_digits=100)
                t_dec = Decimal(str(tau))
                cur_cx = self.start_cx + t_dec * self.delta_cx
                cur_cy = self.start_cy + t_dec * self.delta_cy
        else:
            n_segs = self.total_segments
            
            # Find which segment tau falls into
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

            k0_cx, k0_cy, k0_w = self.waypoints[seg_idx]
            k1_cx, k1_cy, k1_w = self.waypoints[seg_idx + 1]
            delta_cx = k1_cx - k0_cx
            delta_cy = k1_cy - k0_cy

            log10_0 = decimal_log10(k0_w)
            log10_1 = decimal_log10(k1_w)
            delta_log10 = log10_1 - log10_0

            if abs(delta_log10) > 1e-9 and (k0_w != k1_w):
                if t_local <= 0.0:
                    cur_w = k0_w
                elif t_local >= 1.0:
                    cur_w = k1_w
                else:
                    cur_w = decimal_interpolate_scale(k0_w, k1_w, t_local, log10_0, delta_log10)

                ensure_decimal_precision(cur_w, extra_digits=100)
                if k0_w > k1_w:
                    denom = k0_w - k1_w
                    ratio = (cur_w - k1_w) / denom if denom != Decimal(0) else Decimal(0)
                    cur_cx = k1_cx - ratio * delta_cx
                    cur_cy = k1_cy - ratio * delta_cy
                else:
                    denom = k1_w - k0_w
                    ratio = (cur_w - k0_w) / denom if denom != Decimal(0) else Decimal(0)
                    cur_cx = k0_cx + ratio * delta_cx
                    cur_cy = k0_cy + ratio * delta_cy
            else:
                cur_w = k0_w
                ensure_decimal_precision(cur_w, extra_digits=100)
                t_dec = Decimal(str(t_local))
                cur_cx = k0_cx + t_dec * delta_cx
                cur_cy = k0_cy + t_dec * delta_cy

        return cur_cx, cur_cy, cur_w, {}


class GeneralMandelbrotMorphVideoWorker(BaseVideoRenderWorker):
    """Morphs General Mandelbrot k-parameter across the timeline."""
    def __init__(self, output_path, target_w, target_h, fps, bitrate_kbps, duration_sec,
                 cx, cy, w, start_kr, end_kr, start_ki, end_ki, gen_n, max_iter, cmap_name,
                 rate_control="crf", crf=16, **kwargs):
        super().__init__(output_path, target_w, target_h, fps, bitrate_kbps, duration_sec, max_iter, cmap_name,
                         rate_control=rate_control, crf=crf, **kwargs)
        self.cx = Decimal(str(cx))
        self.cy = Decimal(str(cy))
        self.w = Decimal(str(w))
        self.start_kr = float(start_kr)
        self.end_kr = float(end_kr)
        self.start_ki = float(start_ki)
        self.end_ki = float(end_ki)
        self.gen_n = int(gen_n)

    def get_frame_state(self, i, total_frames):
        t = float(i) / max(1.0, float(total_frames - 1))
        cur_kr = self.start_kr + t * (self.end_kr - self.start_kr)
        cur_ki = self.start_ki + t * (self.end_ki - self.start_ki)
        return self.cx, self.cy, self.w, {
            'gen_kr': cur_kr, 'gen_ki': cur_ki,
            'gen_n': self.gen_n, 'fractal_type': 4
        }


class IterationRevealVideoWorker(BaseVideoRenderWorker):
    """Sweeps max_iter across the timeline while keeping coordinates fixed."""
    def __init__(self, output_path, target_w, target_h, fps, bitrate_kbps, duration_sec,
                 cx, cy, w, start_iter, end_iter, sweep_curve, max_iter, cmap_name,
                 rate_control="crf", crf=16, **kwargs):
        super().__init__(output_path, target_w, target_h, fps, bitrate_kbps, duration_sec, max_iter, cmap_name,
                         rate_control=rate_control, crf=crf, **kwargs)
        self.dynamic_iter_mode = "Off"
        self.cx = Decimal(str(cx))
        self.cy = Decimal(str(cy))
        self.w = Decimal(str(w))
        self.start_iter = max(1, int(start_iter))
        self.end_iter = max(1, int(end_iter))
        self.sweep_curve = str(sweep_curve).lower()

    def get_frame_state(self, i, total_frames):
        t = float(i) / max(1.0, float(total_frames - 1))
        if "log" in self.sweep_curve or "exp" in self.sweep_curve:
            ratio = self.end_iter / max(1.0, float(self.start_iter))
            cur_iter = int(round(float(self.start_iter) * (ratio ** t)))
        elif "quad" in self.sweep_curve:
            cur_iter = int(round(self.start_iter + (t ** 2) * (self.end_iter - self.start_iter)))
        elif "cube" in self.sweep_curve or "cubic" in self.sweep_curve:
            cur_iter = int(round(self.start_iter + (t ** 3) * (self.end_iter - self.start_iter)))
        else:
            cur_iter = int(round(self.start_iter + t * (self.end_iter - self.start_iter)))

        cur_iter = max(1, cur_iter)
        return self.cx, self.cy, self.w, {'max_iter': cur_iter}