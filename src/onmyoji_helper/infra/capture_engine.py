"""GDI BitBlt Screen Capture Engine for Onmyoji Tactical Helper.

Provides low-latency Windows GDI BitBlt client-area capture, dynamic black letterbox/pillarbox
cropping with exact offset tracking (`CropOffset`), and guaranteed GDI handle release.
"""

import ctypes
import logging
import os
import time
from typing import Any

import cv2
import numpy as np

from onmyoji_helper.domain.models import CaptureFrame, CropOffset

ImageGrab: Any = None
gw: Any = None
win32con: Any = None
win32gui: Any = None
win32process: Any = None
win32ui: Any = None

try:
    from PIL import ImageGrab as _ImageGrab

    ImageGrab = _ImageGrab
except (ImportError, OSError):
    pass

try:
    import pygetwindow as _gw

    gw = _gw
except (ImportError, NotImplementedError, OSError):
    pass

try:
    import win32con as _win32con
    import win32gui as _win32gui
    import win32process as _win32process
    import win32ui as _win32ui

    win32con = _win32con
    win32gui = _win32gui
    win32process = _win32process
    win32ui = _win32ui
except (ImportError, NotImplementedError, OSError):
    pass

logger = logging.getLogger("OnmyojiHelper")

OCCLUDED_BROWSER_WARNING: str = "Target browser window occluded — bring YouTube window to front"

EXCLUDED_WINDOW_KEYWORDS: tuple[str, ...] = (
    "Google Chrome",
    "Microsoft​ Edge",
    "Microsoft Edge",
    "Mozilla Firefox",
    "File Explorer",
    "檔案總管",
    "Visual Studio Code",
    "Notepad",
    "Discord",
)

_BROWSER_PLAYER_KEYWORDS: tuple[str, ...] = (
    "youtube",
    "chrome",
    "edge",
    "firefox",
    "brave",
    "opera",
    "bilibili",
)
_SANDBOX_EXCLUDED_WINDOW_TITLES: tuple[str, ...] = (
    "program manager",
    "onmyoji target overlay",
    "ai 助手",
    "ai tactical advisor",
    "onmyoji helper",
    "onmyoji tactical helper",
    "陰陽師鬥技助手",
    "settings",
    "windows input experience",
)
_SANDBOX_PRIORITY_KEYWORDS: tuple[str, ...] = (
    "youtube",
    "陰陽師",
    "onmyoji",
    "chrome",
    "edge",
    "firefox",
    "brave",
    "vlc",
)


def _trim_flat_browser_strips(
    small_bgr: np.ndarray,
    small_gray: np.ndarray,
    small_tex: np.ndarray,
) -> tuple[int, int, int, int] | None:
    """Locates the embedded 16:9 video rectangle inside a framed browser/YouTube window."""
    sh, sw = small_gray.shape[:2]
    if sw < 48 or sh < 32:
        return None

    gx = np.abs(cv2.Sobel(small_gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(small_gray, cv2.CV_32F, 0, 1, ksize=3))
    grad = gx + gy
    sat = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)

    # Estimate webpage background from lower-80% side margins so Chrome's top bar color doesn't skew bg_bgr
    y_margin_start = min(sh - 4, int(sh * 0.20))
    edge_w = max(3, int(sw * 0.02))
    left_strip = small_bgr[y_margin_start:, :edge_w, :].reshape(-1, 3)
    right_strip = small_bgr[y_margin_start:, sw - edge_w :, :].reshape(-1, 3)
    border_pixels = np.vstack([left_strip, right_strip]).astype(np.float32)
    bg_bgr = np.median(border_pixels, axis=0)

    diff_bg = np.max(np.abs(small_bgr.astype(np.float32) - bg_bgr), axis=2)
    active = ((diff_bg > 18.0) | (grad > 22.0) | (sat > 24.0) | (small_tex > 12.0)).astype(np.uint8)

    # Skip top browser chrome rows where EITHER texture is flat across the bar OR pixels match bg_bgr
    row_active = np.mean(active, axis=1)
    row_tex_mean = np.mean(small_tex, axis=1)
    row_sat_mean = np.mean(sat, axis=1)
    y_chrome_end = 0
    max_chrome_scan = min(sh // 4, int(sh * 0.24))
    for y in range(max_chrome_scan):
        is_flat_chrome = (row_tex_mean[y] < 6.0) and (row_sat_mean[y] < 18.0)
        if row_active[y] < 0.35 or is_flat_chrome:
            y_chrome_end = y + 1

    sub_active = active[y_chrome_end:, :].copy()
    if sub_active.shape[0] < int(sh * 0.36):
        return None

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    closed = cv2.morphologyEx(sub_active, cv2.MORPH_CLOSE, kernel)
    col_energy = np.mean(closed, axis=0)
    row_energy = np.mean(closed, axis=1)

    active_rows = np.flatnonzero(row_energy >= 0.25)
    if active_rows.size < int(sh * 0.36):
        return None

    gaps = np.where(np.diff(active_rows) >= 3)[0]
    splits = np.split(active_rows, gaps + 1) if gaps.size > 0 else [active_rows]
    best_band = max(splits, key=lambda arr: arr.size)
    vy0_rel = int(best_band[0])
    vy1_rel = int(best_band[-1]) + 1

    band_closed = closed[vy0_rel:vy1_rel, :]
    band_col_energy = np.mean(band_closed, axis=0)
    active_cols = np.flatnonzero(band_col_energy >= 0.28)
    if active_cols.size < int(sw * 0.42):
        active_cols = np.flatnonzero(col_energy >= 0.28)
    if active_cols.size < int(sw * 0.42):
        return None

    c_gaps = np.where(np.diff(active_cols) >= 3)[0]
    c_splits = np.split(active_cols, c_gaps + 1) if c_gaps.size > 0 else [active_cols]
    best_cols = max(c_splits, key=lambda arr: arr.size)
    vx0_s = int(best_cols[0])
    vx1_s = int(best_cols[-1]) + 1
    vy0_s = y_chrome_end + vy0_rel
    vy1_s = y_chrome_end + vy1_rel

    vw_s = vx1_s - vx0_s
    vh_s = vy1_s - vy0_s
    if vw_s < int(sw * 0.42) or vh_s < int(sh * 0.36):
        return None
    if (vw_s * vh_s) > int(0.90 * sw * sh):
        return None
    aspect = vw_s / float(max(1, vh_s))
    if not (1.45 <= aspect <= 2.35):
        return None

    # Confirm cropped-away outer margins are genuinely low-activity chrome/background
    outside_mask = np.ones((sh, sw), dtype=bool)
    outside_mask[vy0_s:vy1_s, vx0_s:vx1_s] = False
    outside_low_tex = (small_tex <= 8.0) | (active == 0)
    if outside_mask.sum() == 0 or float(np.mean(outside_low_tex[outside_mask])) < 0.55:
        return None
    return vx0_s, vy0_s, vx1_s, vy1_s


def _trim_theater_or_light_browser_frame(
    base_gray: np.ndarray,
) -> tuple[int, int, int, int] | None:
    """Extracts the active player box from Light-Mode or Theater-Mode YouTube watch pages."""
    bh, bw = base_gray.shape[:2]
    if bw < 480 or bh < 300:
        return None

    row_slice = base_gray[:, : max(1, bw - 20)]
    row_white = np.mean(row_slice > 240, axis=1)
    row_std = np.std(row_slice, axis=1)
    row_mean = np.mean(row_slice, axis=1)

    pure_white_rows = (row_white >= 0.88) & (row_std < 12.0)
    y_bot_white: int | None = None
    run = 0
    for y in range(int(bh * 0.45), bh):
        if pure_white_rows[y]:
            run += 1
            if run >= 5:
                y_bot_white = y - run + 1
                break
        else:
            run = 0

    if y_bot_white is None:
        return None

    vy1 = y_bot_white
    for step in range(1, 11):
        yr = y_bot_white - step
        if yr <= int(bh * 0.36):
            break
        if row_std[yr] < 12.0 and (row_mean[yr] < 32.0 or abs(row_mean[yr] - 105.0) < 35.0):
            vy1 = yr
        else:
            break

    vy0 = 0
    max_top = max(0, min(vy1 - int(bh * 0.36), int(bh * 0.22)))
    if max_top > 0:
        flat_top = (row_std[:max_top] < 12.0) & (
            (row_mean[:max_top] < 40.0) | (row_mean[:max_top] > 235.0)
        )
        if np.any(flat_top):
            last_flat = int(np.flatnonzero(flat_top)[-1])
            if last_flat >= 4:
                vy0 = last_flat + 1

    vx0, vx1 = 0, bw
    col_slice = base_gray[vy0:vy1, :]
    col_mean = np.mean(col_slice, axis=0)
    col_white = np.mean(col_slice > 240, axis=0)

    for x in range(0, int(bw * 0.25)):
        if col_white[x] >= 0.85:
            vx0 = x + 1
        else:
            break

    gutter_start = int(bw * 0.42)
    white_cols = col_white[gutter_start:] >= 0.85
    if np.any(white_cols):
        gutter_run = 0
        for idx, is_w in enumerate(white_cols):
            if is_w:
                gutter_run += 1
                if gutter_run >= 6:
                    vx1 = gutter_start + idx - gutter_run + 1
                    break
            else:
                gutter_run = 0

    for x in range(vx1 - 1, max(vx0 + gutter_start, vx1 - 24), -1):
        if col_mean[x] >= 195.0:
            vx1 = x
        else:
            break

    vw, vh = vx1 - vx0, vy1 - vy0
    if vw < int(bw * 0.42) or vh < int(bh * 0.36):
        return None
    if (vw * vh) > int(0.90 * bw * bh):
        return None
    aspect = vw / float(max(1, vh))
    if not (1.45 <= aspect <= 2.48):
        return None
    return vx0, vy0, vx1, vy1


def crop_video_viewport(
    img_bgr: np.ndarray,
    temp_gray: np.ndarray,
    window_title: str = "",
    need_gray: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, CropOffset]:
    """Extracts the embedded 16:9 video viewport from a browser window while leaving fullscreen 1:1."""
    base_bgr, base_gray, base_crop = crop_black_borders(img_bgr, temp_gray, need_gray=True)
    assert base_gray is not None

    title_low = (window_title or "").lower()
    if not any(tok in title_low for tok in _BROWSER_PLAYER_KEYWORDS):
        return base_bgr, (base_gray if need_gray else None), base_crop

    bh, bw = base_bgr.shape[:2]
    if bw < 480 or bh < 300:
        return base_bgr, (base_gray if need_gray else None), base_crop

    light_box = _trim_theater_or_light_browser_frame(base_gray)
    if light_box is not None:
        lx0, ly0, lx1, ly1 = light_box
        out_bgr = base_bgr[ly0:ly1, lx0:lx1]
        out_gray = base_gray[ly0:ly1, lx0:lx1] if need_gray else None
        raw_h, raw_w = img_bgr.shape[:2]
        return (
            out_bgr,
            out_gray,
            CropOffset(
                x0=base_crop.x0 + lx0,
                y0=base_crop.y0 + ly0,
                client_w=(base_crop.client_w or raw_w),
                client_h=(base_crop.client_h or raw_h),
            ),
        )

    # Compute local high-frequency texture BEFORE downscaling so fullscreen noise isn't smoothed into flat gray
    local_blur = cv2.GaussianBlur(base_gray, (5, 5), 0)
    local_tex = cv2.absdiff(base_gray, local_blur)

    scale = min(1.0, 320.0 / float(max(bw, bh)))
    sw = max(48, int(round(bw * scale)))
    sh = max(32, int(round(bh * scale)))
    small_bgr = cv2.resize(base_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    small_gray = cv2.resize(base_gray, (sw, sh), interpolation=cv2.INTER_AREA)
    small_tex = cv2.resize(local_tex, (sw, sh), interpolation=cv2.INTER_AREA)

    box_s = _trim_flat_browser_strips(small_bgr, small_gray, small_tex)
    if box_s is None:
        return base_bgr, (base_gray if need_gray else None), base_crop

    vx0 = max(0, min(bw - 1, int(round(box_s[0] / scale))))
    vy0 = max(0, min(bh - 1, int(round(box_s[1] / scale))))
    vx1 = max(vx0 + 1, min(bw, int(round(box_s[2] / scale))))
    vy1 = max(vy0 + 1, min(bh, int(round(box_s[3] / scale))))

    vw, vh = vx1 - vx0, vy1 - vy0
    if vw < int(bw * 0.42) or vh < int(bh * 0.36) or (vw * vh) > int(0.90 * bw * bh):
        return base_bgr, (base_gray if need_gray else None), base_crop

    out_bgr = base_bgr[vy0:vy1, vx0:vx1]
    out_gray = base_gray[vy0:vy1, vx0:vx1] if need_gray else None
    raw_h, raw_w = img_bgr.shape[:2]
    return (
        out_bgr,
        out_gray,
        CropOffset(
            x0=base_crop.x0 + vx0,
            y0=base_crop.y0 + vy0,
            client_w=(base_crop.client_w or raw_w),
            client_h=(base_crop.client_h or raw_h),
        ),
    )


def crop_black_borders(
    img_bgr: np.ndarray,
    temp_gray: np.ndarray,
    need_gray: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, CropOffset]:
    """Crops genuine symmetric letterbox/pillarbox bars or DWM DPI margins safely.

    Leaves mostly-dark cutscene frames and single-sided asymmetric dark ult bottoms uncropped
    so `CoordinateMapper` never computes distorted 1.2x+ DPI scale factors.
    """
    height, width = temp_gray.shape[:2]
    rows_nonblack = np.any(temp_gray > 0, axis=1)
    cols_nonblack = np.any(temp_gray > 0, axis=0)
    full_crop = CropOffset(x0=0, y0=0, client_w=width, client_h=height)

    if not (rows_nonblack.any() and cols_nonblack.any()):
        return img_bgr, (temp_gray if need_gray else None), full_crop

    row_indices = np.flatnonzero(rows_nonblack)
    col_indices = np.flatnonzero(cols_nonblack)
    y0, y1 = int(row_indices[0]), int(row_indices[-1]) + 1
    x0, x1 = int(col_indices[0]), int(col_indices[-1]) + 1

    crop_w = x1 - x0
    crop_h = y1 - y0
    if crop_w < int(width * 0.45) or crop_h < int(height * 0.45):
        return img_bgr, (temp_gray if need_gray else None), full_crop

    right_black = width - x1
    bottom_black = height - y1
    is_sym_x = x0 >= 12 and right_black >= 12 and abs(right_black - x0) <= max(16, int(width * 0.03))
    is_sym_y = y0 >= 12 and bottom_black >= 12 and abs(bottom_black - y0) <= max(16, int(height * 0.03))

    scale_x = x1 / float(width) if width > 0 else 1.0
    scale_y = y1 / float(height) if height > 0 else 1.0
    is_dwm_dpi = (
        x0 < 12
        and y0 < 12
        and right_black >= 16
        and bottom_black >= 16
        and abs(scale_x - scale_y) <= 0.045
        and 0.35 <= scale_x <= 0.96
    )
    is_dpi_letterbox = (
        x0 <= 2
        and y0 >= 12
        and bottom_black >= (y0 - 4)
        and right_black >= 16
        and abs(scale_x - ((y1 + y0) / float(height))) <= 0.045
    )
    is_dpi_pillarbox = (
        y0 <= 2
        and x0 >= 12
        and right_black >= (x0 - 4)
        and bottom_black >= 16
        and abs(((x1 + x0) / float(width)) - scale_y) <= 0.045
    )

    if is_dwm_dpi:
        crop_x0, crop_x1, crop_y0, crop_y1 = 0, x1, 0, y1
        sym_pad_x, sym_pad_y = 0, 0
    elif is_dpi_letterbox:
        crop_x0, crop_x1, crop_y0, crop_y1 = 0, x1, y0, y1
        sym_pad_x, sym_pad_y = 0, y0
    elif is_dpi_pillarbox:
        crop_x0, crop_x1, crop_y0, crop_y1 = x0, x1, 0, y1
        sym_pad_x, sym_pad_y = x0, 0
    elif is_sym_x or is_sym_y:
        crop_x0, crop_x1 = (x0, x1) if is_sym_x else (0, width)
        crop_y0, crop_y1 = (y0, y1) if is_sym_y else (0, height)
        sym_pad_x = x0 if is_sym_x else 0
        sym_pad_y = y0 if is_sym_y else 0
    else:
        return img_bgr, (temp_gray if need_gray else None), full_crop

    out_bgr = img_bgr[crop_y0:crop_y1, crop_x0:crop_x1]
    out_gray = temp_gray[crop_y0:crop_y1, crop_x0:crop_x1] if need_gray else None
    return (
        out_bgr,
        out_gray,
        CropOffset(x0=sym_pad_x, y0=sym_pad_y, client_w=width, client_h=height),
    )


class CaptureEngine:
    """High-performance GDI BitBlt window capture engine with dynamic border-crop metadata."""

    def __init__(self, target_title: str = "陰陽師Onmyoji") -> None:
        """Initializes the capture engine with a target window title filter.

        Args:
            target_title: Substring filter for identifying the target game client window.
        """
        self.target_title: str = target_title
        self._last_err_log_time: float = 0.0
        self.last_capture_occluded: bool = False

    def find_windows(self) -> list[Any]:
        """Searches desktop windows matching the target game title while excluding browsers/editors."""
        if gw is None:
            return []
        all_windows = gw.getAllWindows()
        found: list[gw.Window] = []
        for win in all_windows:
            title = win.title or ""
            if self.target_title not in title:
                continue
            if any(excluded in title for excluded in EXCLUDED_WINDOW_KEYWORDS):
                continue
            found.append(win)
        return found

    @staticmethod
    def _is_capturable_window(hwnd: int, exclude_self_pid: bool = True) -> tuple[bool, str]:
        if not hwnd or win32gui is None:
            return False, ""
        try:
            if not win32gui.IsWindow(hwnd) or not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
                return False, ""
            title = str(win32gui.GetWindowText(hwnd) or "").strip()
            if not title:
                return False, ""
            title_low = title.lower()
            if any(ex in title_low for ex in _SANDBOX_EXCLUDED_WINDOW_TITLES):
                return False, ""
            if exclude_self_pid and win32process is not None:
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                if int(pid) == os.getpid():
                    return False, ""
            left, top, right, bottom = win32gui.GetClientRect(hwnd)
            if (right - left) < 320 or (bottom - top) < 200:
                return False, ""
            return True, title
        except Exception:
            return False, ""

    @classmethod
    def list_capturable_windows(cls, exclude_self_pid: bool = True) -> list[tuple[int, str]]:
        """Lists visible non-minimized desktop windows suitable for sandbox YouTube/video capture."""
        if win32gui is None:
            return []
        results: list[tuple[int, int, str]] = []

        def _enum_cb(hwnd: int, _lparam: Any) -> bool:
            ok, title = cls._is_capturable_window(hwnd, exclude_self_pid=exclude_self_pid)
            if ok:
                t_low = title.lower()
                prio = next(
                    (idx for idx, kw in enumerate(_SANDBOX_PRIORITY_KEYWORDS) if kw in t_low),
                    len(_SANDBOX_PRIORITY_KEYWORDS),
                )
                results.append((prio, int(hwnd), title))
            return True

        try:
            win32gui.EnumWindows(_enum_cb, None)
        except Exception as exc:
            logger.debug(f"[CaptureEngine] EnumWindows skipped: {exc}")
            return []
        results.sort(key=lambda item: (item[0], item[2].lower()))
        return [(hwnd, title) for _, hwnd, title in results]

    @classmethod
    def get_foreground_capturable_window(
        cls, exclude_self_pid: bool = True
    ) -> tuple[int, str] | None:
        """Returns `(root_hwnd, title)` for the current foreground desktop window if capturable."""
        if win32gui is None:
            return None
        try:
            fg = int(win32gui.GetForegroundWindow() or 0)
            if not fg:
                return None
            if win32con is not None:
                root = int(win32gui.GetAncestor(fg, win32con.GA_ROOT) or fg)
            else:
                root = fg
            ok, title = cls._is_capturable_window(root, exclude_self_pid=exclude_self_pid)
            return (root, title) if ok else None
        except Exception:
            return None

    @classmethod
    def is_client_region_occluded(cls, hwnd: int, width: int, height: int) -> bool:
        """Checks via `WindowFromPoint` whether another opaque window covers the client area."""
        if not hwnd or width <= 0 or height <= 0 or win32gui is None:
            return False
        try:
            sx, sy = win32gui.ClientToScreen(hwnd, (0, 0))
            if win32con is not None:
                target_root = int(win32gui.GetAncestor(hwnd, win32con.GA_ROOT) or hwnd)
            else:
                target_root = int(hwnd)

            sample_ratios = (
                (0.50, 0.50),
                (0.30, 0.35),
                (0.70, 0.35),
                (0.30, 0.65),
                (0.70, 0.65),
            )
            occluded_count = 0
            for idx, (rx, ry) in enumerate(sample_ratios):
                px = int(sx + width * rx)
                py = int(sy + height * ry)
                pt_hwnd = int(win32gui.WindowFromPoint((px, py)) or 0)
                if not pt_hwnd:
                    continue
                if win32con is not None:
                    pt_root = int(win32gui.GetAncestor(pt_hwnd, win32con.GA_ROOT) or pt_hwnd)
                else:
                    pt_root = pt_hwnd
                if pt_root == target_root:
                    continue
                pt_title = str(win32gui.GetWindowText(pt_root) or "").lower()
                if "onmyoji target overlay" in pt_title:
                    continue
                if idx == 0:
                    return True
                occluded_count += 1
                if occluded_count >= 2:
                    return True
            return False
        except Exception:
            return False

    def capture_frame(
        self,
        hwnd: int,
        need_gray: bool = True,
        window_title: str = "",
        allow_dwm_fallback: bool = False,
        allow_video_viewport_crop: bool = False,
    ) -> CaptureFrame | None:
        """Captures a window frame via GDI BitBlt and preserves exact border-crop offsets."""
        self.last_capture_occluded = False
        hwnd_dc = None
        mfc_dc = None
        save_dc = None
        save_bitmap = None

        try:
            if win32gui is None or win32ui is None or win32con is None:
                return None
            if not hwnd or not win32gui.IsWindow(hwnd):
                return None

            left, top, right, bottom = win32gui.GetClientRect(hwnd)
            width, height = right - left, bottom - top
            if width <= 0 or height <= 0:
                return None

            hwnd_dc = win32gui.GetDC(hwnd)
            if not hwnd_dc:
                return None

            mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
            save_dc = mfc_dc.CreateCompatibleDC()

            save_bitmap = win32ui.CreateBitmap()
            save_bitmap.CreateCompatibleBitmap(mfc_dc, width, height)
            save_dc.SelectObject(save_bitmap)

            save_dc.BitBlt((0, 0), (width, height), mfc_dc, (0, 0), win32con.SRCCOPY)

            signed_ints_array = save_bitmap.GetBitmapBits(True)
            img = np.frombuffer(signed_ints_array, dtype="uint8").reshape((height, width, 4))

            img_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            temp_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

            if allow_dwm_fallback and float(np.std(temp_gray)) < 2.0:
                windll = getattr(ctypes, "windll", None)
                user32 = getattr(windll, "user32", None)
                if user32 is not None and hasattr(user32, "PrintWindow"):
                    try:
                        pw_ok = int(user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), 2))
                        if pw_ok:
                            pw_bits = save_bitmap.GetBitmapBits(True)
                            pw_arr = np.frombuffer(pw_bits, dtype="uint8").reshape((height, width, 4))
                            pw_bgr = cv2.cvtColor(pw_arr, cv2.COLOR_BGRA2BGR)
                            pw_gray = cv2.cvtColor(pw_bgr, cv2.COLOR_BGR2GRAY)
                            if float(np.std(pw_gray)) >= 2.0:
                                img_bgr, temp_gray = pw_bgr, pw_gray
                    except Exception as exc:
                        logger.debug(f"[CaptureEngine] PrintWindow fallback note: {exc}")

                if float(np.std(temp_gray)) < 2.0:
                    if self.is_client_region_occluded(hwnd, width, height):
                        self.last_capture_occluded = True
                        return None
                    if ImageGrab is not None:
                        try:
                            sx, sy = win32gui.ClientToScreen(hwnd, (0, 0))
                            grabbed = ImageGrab.grab(
                                bbox=(sx, sy, sx + width, sy + height), all_screens=True
                            )
                            grab_bgr = cv2.cvtColor(np.asarray(grabbed), cv2.COLOR_RGB2BGR)
                            if grab_bgr.shape[:2] != (height, width):
                                grab_bgr = cv2.resize(
                                    grab_bgr, (width, height), interpolation=cv2.INTER_LINEAR
                                )
                            grab_gray = cv2.cvtColor(grab_bgr, cv2.COLOR_BGR2GRAY)
                            if float(np.std(grab_gray)) >= 2.0:
                                img_bgr, temp_gray = grab_bgr, grab_gray
                        except Exception as exc:
                            logger.debug(f"[CaptureEngine] ImageGrab fallback note: {exc}")

            if allow_video_viewport_crop:
                out_bgr, out_gray, crop_offset = crop_video_viewport(
                    img_bgr, temp_gray, window_title=window_title, need_gray=need_gray
                )
            else:
                out_bgr, out_gray, crop_offset = crop_black_borders(
                    img_bgr, temp_gray, need_gray=need_gray
                )

            return CaptureFrame(
                bgr=out_bgr,
                gray=out_gray,
                hwnd=int(hwnd),
                window_title=window_title,
                crop=crop_offset,
            )

        except Exception as exc:
            now = time.time()
            if now - self._last_err_log_time >= 5.0:
                self._last_err_log_time = now
                logger.warning(f"⚠️ [CaptureEngine] BitBlt 截圖異常 (hwnd={hwnd}): {exc}")
            return None

        finally:
            if save_bitmap is not None:
                try:
                    win32gui.DeleteObject(save_bitmap.GetHandle())
                except Exception as exc:
                    logger.debug(f"[CaptureEngine] DeleteObject cleanup note: {exc}")
            if save_dc is not None:
                try:
                    save_dc.DeleteDC()
                except Exception as exc:
                    logger.debug(f"[CaptureEngine] save_dc.DeleteDC cleanup note: {exc}")
            if mfc_dc is not None:
                try:
                    mfc_dc.DeleteDC()
                except Exception as exc:
                    logger.debug(f"[CaptureEngine] mfc_dc.DeleteDC cleanup note: {exc}")
            if hwnd_dc is not None and hwnd:
                try:
                    win32gui.ReleaseDC(hwnd, hwnd_dc)
                except Exception as exc:
                    logger.debug(f"[CaptureEngine] ReleaseDC cleanup note: {exc}")

    def capture_window_bitblt(
        self,
        hwnd: int,
        need_gray: bool = True,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Backwards-compatible tuple wrapper returning `(img_gray, img_bgr)`."""
        frame = self.capture_frame(hwnd=hwnd, need_gray=need_gray)
        if frame is None:
            return None, None
        return frame.gray, frame.bgr
