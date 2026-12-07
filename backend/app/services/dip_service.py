import time
import uuid
from pathlib import Path
from typing import Tuple, Dict, Any
import cv2
import numpy as np
from PIL import Image

from backend.app.core.config import settings
from backend.app.schemas.dip import DIPOperationParams, ImageStatistics, HistogramData


class DIPService:
    @staticmethod
    def compute_statistics(image_bgr: np.ndarray, is_edge_map: bool = False, mask: np.ndarray = None) -> ImageStatistics:
        h, w = image_bgr.shape[:2]
        aspect_ratio = round(w / float(h), 3) if h > 0 else 1.0
        channels = 1 if len(image_bgr.shape) == 2 else image_bgr.shape[2]

        if channels == 1:
            gray = image_bgr
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        else:
            bgr = image_bgr
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # RGB channels
        b, g, r = cv2.split(bgr)
        mean_r = float(np.mean(r))
        mean_g = float(np.mean(g))
        mean_b = float(np.mean(b))
        std_r = float(np.std(r))
        std_g = float(np.std(g))
        std_b = float(np.std(b))

        # HSV stats
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = cv2.split(hsv)
        mean_h = float(np.mean(h_ch))
        mean_s = float(np.mean(s_ch))
        mean_v = float(np.mean(v_ch))

        # Contrast (Michelson) & Perceived Brightness (ITU-R BT.601)
        min_val = float(np.min(gray))
        max_val = float(np.max(gray))
        contrast_michelson = round((max_val - min_val) / (max_val + min_val + 1e-5), 3)
        brightness_perceived = round(0.299 * mean_r + 0.587 * mean_g + 0.114 * mean_b, 2)

        # Dominant color hex
        dom_hex = f"#{int(mean_r):02x}{int(mean_g):02x}{int(mean_b):02x}"

        # Edge pixel density if applicable
        edge_density = None
        if is_edge_map or channels == 1:
            edge_density = round(float(np.count_nonzero(gray > 0)) / (w * h) * 100.0, 2)

        # Segmented coverage percent
        segmented_coverage = None
        if mask is not None:
            segmented_coverage = round(float(np.count_nonzero(mask > 0)) / (w * h) * 100.0, 2)

        return ImageStatistics(
            width=w,
            height=h,
            aspect_ratio=aspect_ratio,
            channels=channels,
            color_space="Grayscale" if channels == 1 else "RGB",
            mean_rgb=[round(mean_r, 2), round(mean_g, 2), round(mean_b, 2)],
            std_rgb=[round(std_r, 2), round(std_g, 2), round(std_b, 2)],
            mean_hsv=[round(mean_h, 2), round(mean_s, 2), round(mean_v, 2)],
            contrast_michelson=contrast_michelson,
            brightness_perceived=brightness_perceived,
            edge_pixel_density=edge_density,
            segmented_coverage_percent=segmented_coverage,
            dominant_color_hex=dom_hex
        )

    @staticmethod
    def add_noise(image_bgr: np.ndarray, noise_type: str, amount: float = 15.0) -> np.ndarray:
        """Optionally injects Gaussian or Salt-and-Pepper noise for spatial filter demonstrations."""
        if not noise_type or noise_type == "none" or amount <= 0:
            return image_bgr

        rng = np.random.default_rng(42)
        if noise_type == "gaussian":
            sigma = float(np.clip(amount, 1.0, 100.0))
            noise = rng.normal(0.0, sigma, image_bgr.shape).astype(np.float32)
            noisy = np.clip(image_bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            return noisy
        elif noise_type == "salt_pepper":
            prob = float(np.clip(amount / 100.0, 0.005, 0.5))
            noisy = image_bgr.copy()
            h, w = image_bgr.shape[:2]
            rand_map = rng.random((h, w))
            noisy[rand_map < (prob / 2.0)] = 255
            noisy[(rand_map >= (prob / 2.0)) & (rand_map < prob)] = 0
            return noisy
        return image_bgr

    @staticmethod
    def compute_histogram(image_bgr: np.ndarray) -> HistogramData:
        if len(image_bgr.shape) == 2:
            gray = image_bgr
            b = g = r = gray
        else:
            b, g, r = cv2.split(image_bgr)
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        # Full 256-bin histogram covering exact intensity values 0..255
        bins = 256
        hist_r = cv2.calcHist([r], [0], None, [bins], [0, 256]).flatten().astype(int).tolist()
        hist_g = cv2.calcHist([g], [0], None, [bins], [0, 256]).flatten().astype(int).tolist()
        hist_b = cv2.calcHist([b], [0], None, [bins], [0, 256]).flatten().astype(int).tolist()
        hist_gray = cv2.calcHist([gray], [0], None, [bins], [0, 256]).flatten().astype(int).tolist()

        return HistogramData(
            red=hist_r,
            green=hist_g,
            blue=hist_b,
            gray=hist_gray
        )

    @classmethod
    def process_operation(
        cls,
        image_bgr: np.ndarray,
        operation: str,
        params: DIPOperationParams
    ) -> Tuple[np.ndarray, bool, np.ndarray, Dict[str, Any]]:
        """
        Executes real OpenCV transformation.
        Returns: (processed_bgr, is_edge_map, segmentation_mask, applied_parameters)
        """
        op = operation.lower().strip()
        is_edge_map = False
        mask = None
        applied_params: Dict[str, Any] = {}

        # Optional input noise injection before running the selected algorithm
        working_bgr = image_bgr
        if params.noise_type and params.noise_type != "none":
            amt = params.noise_amount if params.noise_amount is not None else 15.0
            working_bgr = cls.add_noise(image_bgr, params.noise_type, amt)
            applied_params["input_noise"] = f"{params.noise_type} ({amt})"

        if op == "grayscale":
            mode = params.grayscale_mode or "standard"
            applied_params.update({"mode": mode})
            if mode == "luminosity":
                b, g, r = cv2.split(working_bgr.astype(np.float32))
                gray_f = 0.2126 * r + 0.7152 * g + 0.0722 * b
                gray = np.clip(gray_f, 0, 255).astype(np.uint8)
            elif mode == "desaturate":
                b, g, r = cv2.split(working_bgr.astype(np.float32))
                gray_f = (np.maximum(np.maximum(r, g), b) + np.minimum(np.minimum(r, g), b)) / 2.0
                gray = np.clip(gray_f, 0, 255).astype(np.uint8)
            else:
                gray = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2GRAY)
            out_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        elif op == "rgb_channels":
            ch = params.isolated_channel or "red"
            b, g, r = cv2.split(working_bgr)
            zeros = np.zeros_like(b)
            applied_params.update({"channel": ch})
            if ch == "red":
                out_img = cv2.merge([zeros, zeros, r])
            elif ch == "green":
                out_img = cv2.merge([zeros, g, zeros])
            elif ch == "blue":
                out_img = cv2.merge([b, zeros, zeros])
            else:
                r_vis = cv2.merge([zeros, zeros, r])
                g_vis = cv2.merge([zeros, g, zeros])
                b_vis = cv2.merge([b, zeros, zeros])
                h, w = working_bgr.shape[:2]
                r_scaled = cv2.resize(r_vis, (w // 3, h))
                g_scaled = cv2.resize(g_vis, (w // 3, h))
                b_scaled = cv2.resize(b_vis, (w - 2 * (w // 3), h))
                out_img = np.hstack([r_scaled, g_scaled, b_scaled])

        elif op == "gaussian_blur":
            k = params.gaussian_kernel_size or 5
            if k % 2 == 0:
                k += 1
            sigma = params.gaussian_sigma or 1.5
            applied_params.update({"kernel_size": k, "sigma": sigma})
            out_img = cv2.GaussianBlur(working_bgr, (k, k), sigmaX=sigma, sigmaY=sigma)

        elif op == "median_filter":
            k = params.median_kernel_size or 5
            if k % 2 == 0:
                k += 1
            applied_params.update({"kernel_size": k})
            out_img = cv2.medianBlur(working_bgr, k)

        elif op == "histogram_equalization":
            method = params.hist_method or "clahe"
            applied_params.update({"method": method})
            ycrcb = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2YCrCb)
            y, cr, cb = cv2.split(ycrcb)

            if method == "global":
                y_eq = cv2.equalizeHist(y)
            else:
                clip = params.clahe_clip_limit or 2.5
                grid = params.clahe_grid_size or 8
                applied_params.update({"clip_limit": clip, "tile_grid_size": grid})
                clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
                y_eq = clahe.apply(y)

            ycrcb_eq = cv2.merge([y_eq, cr, cb])
            out_img = cv2.cvtColor(ycrcb_eq, cv2.COLOR_YCrCb2BGR)

        elif op == "contrast_enhancement":
            alpha = params.contrast_alpha if params.contrast_alpha is not None else 1.2
            beta = params.brightness_beta if params.brightness_beta is not None else 10
            gamma = params.gamma if params.gamma is not None else 1.0
            applied_params.update({"alpha": alpha, "beta": beta, "gamma": gamma})

            adjusted = cv2.convertScaleAbs(working_bgr, alpha=alpha, beta=beta)
            if abs(gamma - 1.0) > 0.05:
                inv_gamma = 1.0 / gamma
                table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
                out_img = cv2.LUT(adjusted, table)
            else:
                out_img = adjusted

        elif op == "thresholding":
            t_type = params.threshold_type or "otsu"
            thresh_val = params.threshold_val if params.threshold_val is not None else 127
            max_val = params.threshold_max_val if params.threshold_max_val is not None else 255
            gray = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2GRAY)
            applied_params.update({"type": t_type, "max_val": max_val})

            if t_type == "otsu":
                computed_t, thresh = cv2.threshold(gray, 0, max_val, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                applied_params["computed_otsu_thresh"] = round(float(computed_t), 1)
            elif t_type == "binary_inv":
                _, thresh = cv2.threshold(gray, thresh_val, max_val, cv2.THRESH_BINARY_INV)
                applied_params["thresh_val"] = thresh_val
            elif t_type == "adaptive_gaussian":
                bs = params.adaptive_block_size or 11
                if bs % 2 == 0:
                    bs += 1
                c = params.adaptive_c if params.adaptive_c is not None else 2
                applied_params.update({"block_size": bs, "c": c})
                thresh = cv2.adaptiveThreshold(gray, max_val, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, bs, c)
            elif t_type == "adaptive_mean":
                bs = params.adaptive_block_size or 11
                if bs % 2 == 0:
                    bs += 1
                c = params.adaptive_c if params.adaptive_c is not None else 2
                applied_params.update({"block_size": bs, "c": c})
                thresh = cv2.adaptiveThreshold(gray, max_val, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, bs, c)
            else:
                _, thresh = cv2.threshold(gray, thresh_val, max_val, cv2.THRESH_BINARY)
                applied_params["thresh_val"] = thresh_val

            mask = thresh
            out_img = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

        elif op == "canny_edge":
            t1 = params.canny_thresh1 if params.canny_thresh1 is not None else 80
            t2 = params.canny_thresh2 if params.canny_thresh2 is not None else 160
            aperture = params.canny_aperture or 3
            if aperture not in (3, 5, 7):
                aperture = 3
            l2 = bool(params.canny_l2_gradient)
            applied_params.update({"thresh1": t1, "thresh2": t2, "aperture": aperture, "l2_gradient": l2})

            blurred = cv2.GaussianBlur(working_bgr, (5, 5), 1.2)
            edges = cv2.Canny(blurred, t1, t2, apertureSize=aperture, L2gradient=l2)
            is_edge_map = True

            dark_bg = cv2.addWeighted(working_bgr, 0.35, np.zeros_like(working_bgr), 0.65, 0)
            edge_color = np.zeros_like(working_bgr)
            edge_color[edges > 0] = [0, 255, 128]
            out_img = np.where(edges[:, :, np.newaxis] > 0, edge_color, dark_bg)

        elif op == "sobel_edge":
            direction = params.sobel_direction or "magnitude"
            ksize = 5 if params.sobel_ksize == 5 else 3
            threshold = params.sobel_threshold if params.sobel_threshold is not None else 40
            applied_params.update({"direction": direction, "ksize": ksize, "threshold": threshold})

            gray = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2GRAY)
            gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
            gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)

            if direction == "x":
                mag = np.abs(gx)
            elif direction == "y":
                mag = np.abs(gy)
            else:
                mag = np.hypot(gx, gy)

            max_mag = float(np.max(mag))
            if max_mag > 0:
                mag_u8 = np.clip((mag / max_mag) * 255.0, 0, 255).astype(np.uint8)
            else:
                mag_u8 = np.zeros_like(gray, dtype=np.uint8)

            if threshold > 0:
                mag_u8 = np.where(mag_u8 >= threshold, mag_u8, 0).astype(np.uint8)

            is_edge_map = True
            out_img = cv2.cvtColor(mag_u8, cv2.COLOR_GRAY2BGR)

        elif op == "rgb_to_hsv":
            comp = params.hsv_component or "full"
            hsv = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2HSV)
            h_ch, s_ch, v_ch = cv2.split(hsv)
            applied_params.update({"component": comp})

            if comp == "hue":
                out_img = cv2.applyColorMap(h_ch * 2, cv2.COLORMAP_HSV)
            elif comp == "saturation":
                out_img = cv2.applyColorMap(s_ch, cv2.COLORMAP_VIRIDIS)
            elif comp == "value":
                out_img = cv2.cvtColor(v_ch, cv2.COLOR_GRAY2BGR)
            else:
                out_img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        elif op == "segmentation":
            method = params.seg_method or "otsu_morphology"
            morph_mode = params.morph_mode or "opening_closing"
            k_size = params.morph_kernel_size or 5
            if k_size % 2 == 0:
                k_size += 1
            applied_params.update({"method": method, "morph_mode": morph_mode, "morph_kernel_size": k_size})

            if method == "color_range_hsv":
                lh = params.hsv_lower_h if params.hsv_lower_h is not None else 0
                uh = params.hsv_upper_h if params.hsv_upper_h is not None else 180
                ls = params.hsv_lower_s if params.hsv_lower_s is not None else 50
                us = params.hsv_upper_s if params.hsv_upper_s is not None else 255
                lv = params.hsv_lower_v if params.hsv_lower_v is not None else 50
                uv = params.hsv_upper_v if params.hsv_upper_v is not None else 255
                applied_params.update({"h_range": [lh, uh], "s_range": [ls, us], "v_range": [lv, uv]})

                hsv = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2HSV)
                raw_mask = cv2.inRange(hsv, np.array([lh, ls, lv]), np.array([uh, us, uv]))
            elif method == "manual_threshold":
                seg_t = params.seg_threshold if params.seg_threshold is not None else 140
                applied_params["seg_threshold"] = seg_t
                gray = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2GRAY)
                _, raw_mask = cv2.threshold(gray, seg_t, 255, cv2.THRESH_BINARY_INV)
                corner_samples = [int(raw_mask[0, 0]), int(raw_mask[0, -1]), int(raw_mask[-1, 0]), int(raw_mask[-1, -1])]
                if sum(corner_samples) / 4.0 > 127:
                    raw_mask = cv2.bitwise_not(raw_mask)
            else:
                gray = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2GRAY)
                blur = cv2.GaussianBlur(gray, (7, 7), 0)
                _, raw_mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                corner_samples = [int(raw_mask[0, 0]), int(raw_mask[0, -1]), int(raw_mask[-1, 0]), int(raw_mask[-1, -1])]
                if sum(corner_samples) / 4.0 > 127:
                    raw_mask = cv2.bitwise_not(raw_mask)

            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
            if morph_mode == "opening":
                mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel, iterations=2)
            elif morph_mode == "closing":
                mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            elif morph_mode == "erosion":
                mask = cv2.erode(raw_mask, kernel, iterations=1)
            elif morph_mode == "dilation":
                mask = cv2.dilate(raw_mask, kernel, iterations=1)
            elif morph_mode == "gradient":
                mask = cv2.morphologyEx(raw_mask, cv2.MORPH_GRADIENT, kernel)
            else:
                opened = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel, iterations=2)
                mask = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=3)

            # For morphological gradient, return crisp boundary visualization directly
            if morph_mode == "gradient":
                is_edge_map = True
                out_img = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            else:
                if morph_mode == "opening_closing":
                    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
                    if num_labels > 1:
                        largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                        mask = np.where(labels == largest_label, 255, 0).astype(np.uint8)

                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                fruit_isolated = cv2.bitwise_and(working_bgr, working_bgr, mask=mask)
                dimmed_bg = cv2.addWeighted(working_bgr, 0.2, np.zeros_like(working_bgr), 0.8, 0)
                out_img = np.where(mask[:, :, np.newaxis] > 0, fruit_isolated, dimmed_bg)
                cv2.drawContours(out_img, contours, -1, (40, 220, 100), 2)

        else:
            out_img = working_bgr.copy()
            applied_params.update({"note": "pass-through fallback"})

        return out_img, is_edge_map, mask, applied_params

