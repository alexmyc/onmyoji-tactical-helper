"""GDI BitBlt Screen Capture Engine for Onmyoji Tactical Helper.

Provides low-latency Windows GDI BitBlt client-area capture, dynamic black letterbox/pillarbox
cropping with exact offset tracking (`CropOffset`), and guaranteed GDI handle release.
"""

import logging
import time
from typing import Any

import cv2
import numpy as np

from onmyoji_helper.domain.models import CaptureFrame, CropOffset

gw: Any = None
win32con: Any = None
win32gui: Any = None
win32ui: Any = None

try:
    import pygetwindow as _gw
    import win32con as _win32con
    import win32gui as _win32gui
    import win32ui as _win32ui

    gw = _gw
    win32con = _win32con
    win32gui = _win32gui
    win32ui = _win32ui
except ImportError:
    pass

logger = logging.getLogger("OnmyojiHelper")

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

    def capture_frame(
        self,
        hwnd: int,
        need_gray: bool = True,
        window_title: str = "",
    ) -> CaptureFrame | None:
        """Captures a window frame via GDI BitBlt and preserves exact black-border crop offsets.

        Args:
            hwnd: Windows handle identifier of the target client window.
            need_gray: Whether to retain and return the aligned grayscale array.
            window_title: Optional human-readable window title for diagnostics.

        Returns:
            `CaptureFrame` containing BGR/gray arrays and `CropOffset`, or `None` on failure.
        """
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
            img = np.frombuffer(signed_ints_array, dtype="uint8")
            img.shape = (height, width, 4)

            img_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            temp_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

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
