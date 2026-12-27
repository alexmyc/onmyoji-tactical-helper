"""Win32 Window Handle Inspection, Extended Styles, and Focus Handback Utilities."""

import ctypes
import logging
import sys
import tkinter as tk
from typing import Any

logger = logging.getLogger("OnmyojiHelper")

Rect = tuple[int, int, int, int]

GWL_EXSTYLE: int = -20
WS_EX_TRANSPARENT: int = 0x00000020
WS_EX_TOOLWINDOW: int = 0x00000080
WS_EX_NOACTIVATE: int = 0x08000000

win32con: Any = None
win32gui: Any = None
win32process: Any = None

if sys.platform == "win32":
    try:
        import win32con as _win32con
        import win32gui as _win32gui
        import win32process as _win32process

        win32con = _win32con
        win32gui = _win32gui
        win32process = _win32process
    except (ImportError, NotImplementedError, OSError) as _win32_err:
        logger.debug(f"[Win32Window] pywin32 modules unavailable ({_win32_err}); falling back to ctypes/no-op.")

    _windll = getattr(ctypes, "windll", None)
    _user32 = getattr(_windll, "user32", None)
    if _user32 is not None:
        _IS_64BIT = ctypes.sizeof(ctypes.c_void_p) == 8
        _LONG_PTR = ctypes.c_ssize_t if _IS_64BIT else ctypes.c_long
        _get_window_long = getattr(_user32, "GetWindowLongPtrW", _user32.GetWindowLongW)
        _set_window_long = getattr(_user32, "SetWindowLongPtrW", _user32.SetWindowLongW)
        _get_window_long.argtypes = [ctypes.c_void_p, ctypes.c_int]
        _get_window_long.restype = _LONG_PTR
        _set_window_long.argtypes = [ctypes.c_void_p, ctypes.c_int, _LONG_PTR]
        _set_window_long.restype = _LONG_PTR
        _user32.GetParent.argtypes = [ctypes.c_void_p]
        _user32.GetParent.restype = ctypes.c_void_p
        _user32.IsIconic.argtypes = [ctypes.c_void_p]
        _user32.IsIconic.restype = ctypes.c_int
        _user32.AttachThreadInput.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int]
        _user32.AttachThreadInput.restype = ctypes.c_int
    else:
        _get_window_long = None
        _set_window_long = None
else:
    _user32 = None
    _get_window_long = None
    _set_window_long = None


def get_root_hwnd(hwnd: int) -> int:
    """Returns the top-level GA_ROOT owner window handle for a given HWND."""
    if not hwnd or win32gui is None or win32con is None:
        return int(hwnd) if hwnd else 0
    try:
        root = win32gui.GetAncestor(hwnd, win32con.GA_ROOT)
        return int(root) if root else int(hwnd)
    except Exception:
        return int(hwnd)


def get_window_pid(hwnd: int) -> int:
    """Returns the Windows Process ID owning the given window handle."""
    if not hwnd or win32process is None:
        return 0
    try:
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        return int(pid)
    except Exception:
        return 0


def get_window_title(hwnd: int) -> str:
    """Safely retrieves a window's title text."""
    if not hwnd or win32gui is None:
        return ""
    try:
        return str(win32gui.GetWindowText(hwnd) or "")
    except Exception:
        return ""


def get_tk_win32_hwnd(tk_window: tk.Misc) -> int:
    """Returns the native outer Win32 wrapper HWND for a Tkinter Toplevel or Tk widget."""
    child_hwnd = int(tk_window.winfo_id())
    if _user32 is None or not child_hwnd:
        return child_hwnd
    raw_parent = _user32.GetParent(child_hwnd)
    parent_hwnd = int(raw_parent) if raw_parent else 0
    return parent_hwnd if parent_hwnd else child_hwnd


def apply_extended_window_style(hwnd: int, style_flags: int, topmost: bool = True) -> None:
    """Overlays Win32 extended window styles (64-bit safe) without activating the window."""
    if not hwnd or _get_window_long is None or _set_window_long is None or win32gui is None or win32con is None:
        return
    current_style = int(_get_window_long(hwnd, GWL_EXSTYLE))
    new_style = current_style | int(style_flags)
    _set_window_long(hwnd, GWL_EXSTYLE, new_style)
    z_order = win32con.HWND_TOPMOST if topmost else win32con.HWND_NOTOPMOST
    win32gui.SetWindowPos(
        hwnd,
        z_order,
        0,
        0,
        0,
        0,
        win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_NOACTIVATE | win32con.SWP_FRAMECHANGED,
    )


def matches_game_foreground(fg_hwnd: int, game_hwnd: int, game_root: int, game_pid: int) -> bool:
    """Returns True if the foreground HWND matches the game HWND, its GA_ROOT, or its process PID."""
    if not fg_hwnd:
        return False
    if fg_hwnd == game_hwnd or fg_hwnd == game_root:
        return True
    if get_root_hwnd(fg_hwnd) == game_root:
        return True
    fg_pid = get_window_pid(fg_hwnd)
    return bool(fg_pid > 0 and game_pid > 0 and fg_pid == game_pid)


def rect_intersection_area(rect_a: Rect, rect_b: Rect) -> int:
    """Returns the intersection area in square pixels between two `(left, top, right, bottom)` rects."""
    ix = max(0, min(int(rect_a[2]), int(rect_b[2])) - max(int(rect_a[0]), int(rect_b[0])))
    iy = max(0, min(int(rect_a[3]), int(rect_b[3])) - max(int(rect_a[1]), int(rect_b[1])))
    return ix * iy


def get_window_outer_rect(hwnd: int, use_root: bool = True) -> Rect | None:
    """Returns physical `(left, top, right, bottom)` bounds via Win32 `GetWindowRect`."""
    if not hwnd or win32gui is None:
        return None
    try:
        target = get_root_hwnd(hwnd) if use_root else int(hwnd)
        if not target or not win32gui.IsWindow(target):
            return None
        left, top, right, bottom = win32gui.GetWindowRect(target)
        if right <= left or bottom <= top:
            return None
        return (int(left), int(top), int(right), int(bottom))
    except Exception:
        return None


def enumerate_monitor_work_areas() -> list[Rect]:
    """Enumerates taskbar-free physical work areas `(left, top, right, bottom)` across all displays."""
    if sys.platform != "win32" or _user32 is None:
        return [(0, 0, 1920, 1080)]

    import ctypes.wintypes as wintypes

    class _MONITORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    areas: list[tuple[bool, Rect]] = []
    proc_type = ctypes.WINFUNCTYPE(
        wintypes.BOOL,
        wintypes.HMONITOR,
        wintypes.HDC,
        ctypes.POINTER(wintypes.RECT),
        wintypes.LPARAM,
    )

    def _callback(hmon: Any, _hdc: Any, _lprect: Any, _lparam: Any) -> bool:
        mi = _MONITORINFO()
        mi.cbSize = ctypes.sizeof(mi)
        if _user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            rc = mi.rcWork
            if rc.right > rc.left and rc.bottom > rc.top:
                is_primary = bool(mi.dwFlags & 1)
                areas.append((is_primary, (int(rc.left), int(rc.top), int(rc.right), int(rc.bottom))))
        return True

    try:
        cb = proc_type(_callback)
        _user32.EnumDisplayMonitors(0, 0, cb, 0)
    except Exception as exc:
        logger.debug(f"[Win32Window] EnumDisplayMonitors fallback: {exc}")

    if not areas:
        try:
            sw = int(_user32.GetSystemMetrics(0) or 1920)
            sh = int(_user32.GetSystemMetrics(1) or 1080)
            return [(0, 0, sw, sh)]
        except Exception:
            return [(0, 0, 1920, 1080)]

    areas.sort(key=lambda item: (0 if item[0] else 1, item[1][0], item[1][1]))
    return [rect for _, rect in areas]


def is_window_above(top_hwnd: int, bottom_hwnd: int, max_steps: int = 128) -> bool:
    """Returns True if `top_hwnd` precedes `bottom_hwnd` in the Win32 Z-order."""
    if not top_hwnd or not bottom_hwnd or top_hwnd == bottom_hwnd or win32gui is None or win32con is None:
        return True
    try:
        curr = int(top_hwnd)
        steps = 0
        while curr and steps < max_steps:
            nxt = int(win32gui.GetWindow(curr, win32con.GW_HWNDNEXT) or 0)
            if nxt == int(bottom_hwnd):
                return True
            curr = nxt
            steps += 1
        # Check reverse briefly: if bottom_hwnd appears BEFORE top_hwnd, top_hwnd is definitely below it
        curr = int(bottom_hwnd)
        steps = 0
        while curr and steps < max_steps:
            nxt = int(win32gui.GetWindow(curr, win32con.GW_HWNDNEXT) or 0)
            if nxt == int(top_hwnd):
                return False
            curr = nxt
            steps += 1
    except Exception:
        return True
    return True


def set_window_outer_rect(
    hwnd: int,
    rect: Rect,
    topmost: bool = True,
    show: bool = True,
) -> bool:
    """Moves and resizes a native window to exact outer `(left, top, right, bottom)` bounds."""
    if not hwnd or win32gui is None or win32con is None:
        return False
    left, top, right, bottom = rect
    w = max(1, int(right) - int(left))
    h = max(1, int(bottom) - int(top))
    try:
        z_order = win32con.HWND_TOPMOST if topmost else win32con.HWND_NOTOPMOST
        flags = win32con.SWP_NOACTIVATE | (win32con.SWP_SHOWWINDOW if show else win32con.SWP_NOZORDER)
        if topmost or not show:
            win32gui.SetWindowPos(int(hwnd), z_order, int(left), int(top), w, h, flags)
        else:
            win32gui.SetWindowPos(int(hwnd), win32con.HWND_NOTOPMOST, int(left), int(top), w, h, flags)
        return True
    except Exception as exc:
        logger.debug(f"[Win32Window] set_window_outer_rect skipped: {exc}")
        return False


def focus_game_root_window(hwnd: int) -> bool:
    """Hands foreground focus back to the game's top-level GA_ROOT window.

    Windows forbids calling SetForegroundWindow directly on child render panes; this helper
    always resolves GA_ROOT first and uses AttachThreadInput fallback if needed.
    """
    if not hwnd or win32gui is None or win32con is None or win32process is None:
        return False
    try:
        root_hwnd = get_root_hwnd(hwnd)
        if (
            not root_hwnd
            or not win32gui.IsWindow(root_hwnd)
            or win32gui.IsIconic(root_hwnd)
            or not win32gui.IsWindowVisible(root_hwnd)
        ):
            return False

        win32gui.ShowWindow(root_hwnd, win32con.SW_SHOW)
        try:
            win32gui.SetForegroundWindow(root_hwnd)
            if get_root_hwnd(win32gui.GetForegroundWindow()) == root_hwnd:
                return True
        except Exception as exc:
            logger.debug(f"[Win32Window] Direct SetForegroundWindow deferred to AttachThreadInput: {exc}")

        fg_hwnd = win32gui.GetForegroundWindow()
        fg_tid = win32process.GetWindowThreadProcessId(fg_hwnd)[0] if fg_hwnd else 0
        target_tid = win32process.GetWindowThreadProcessId(root_hwnd)[0]
        attached = False
        try:
            if _user32 is not None and fg_tid and target_tid and fg_tid != target_tid:
                attached = bool(_user32.AttachThreadInput(fg_tid, target_tid, True))
            win32gui.BringWindowToTop(root_hwnd)
            win32gui.SetForegroundWindow(root_hwnd)
            return get_root_hwnd(win32gui.GetForegroundWindow()) == root_hwnd
        finally:
            if attached and _user32 is not None:
                try:
                    _user32.AttachThreadInput(fg_tid, target_tid, False)
                except Exception as exc:
                    logger.debug(f"[Win32Window] AttachThreadInput detach note: {exc}")
    except Exception as exc:
        logger.debug(f"⚠️ [Win32Window] 自動交還遊戲焦點失敗: {exc}")
        return False
