"""Background WM_INPUT mouse listener.

Raw input is delivered *after* the Raw Accel filter driver, i.e. these are the counts a
raw-input game sees. Uses a message-only window with RIDEV_INPUTSINK so it also works
while another window has focus. Every packet also carries the cursor position at processing
time (desktop modes measure what the user sees: pixels after Windows pointer ballistics).

Precision Touchpads: Windows synthesizes their cursor motion itself and delivers it as mouse
raw input with ``hDevice == 0`` (real mice always have a handle), which is how packets are told
apart. Software-injected input (SendInput) also has no handle and is counted as touchpad.
"""

from __future__ import annotations

import ctypes
import threading
import time
from collections import deque
from ctypes import wintypes
from typing import NamedTuple

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

WM_INPUT = 0x00FF
WM_CLOSE = 0x0010
WM_DESTROY = 0x0002
RID_INPUT = 0x10000003
RIM_TYPEMOUSE = 0
RIDEV_INPUTSINK = 0x00000100
RIDEV_REMOVE = 0x00000001
MOUSE_MOVE_ABSOLUTE = 0x01
HWND_MESSAGE = wintypes.HWND(-3)

BTN_LEFT_DOWN = 0x0001
BTN_LEFT_UP = 0x0002
BTN_RIGHT_DOWN = 0x0004
BTN_RIGHT_UP = 0x0008
BTN_MIDDLE_DOWN = 0x0010
BTN_MIDDLE_UP = 0x0020
BTN_ANY_DOWN = 0x0001 | 0x0004 | 0x0010 | 0x0040 | 0x0100
BTN_ANY_UP = 0x0002 | 0x0008 | 0x0020 | 0x0080 | 0x0200

LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


class RAWINPUTDEVICE(ctypes.Structure):
    _fields_ = [("usUsagePage", wintypes.USHORT), ("usUsage", wintypes.USHORT),
                ("dwFlags", wintypes.DWORD), ("hwndTarget", wintypes.HWND)]


class RAWINPUTHEADER(ctypes.Structure):
    _fields_ = [("dwType", wintypes.DWORD), ("dwSize", wintypes.DWORD),
                ("hDevice", wintypes.HANDLE), ("wParam", wintypes.WPARAM)]


class _BTN(ctypes.Structure):
    _fields_ = [("usButtonFlags", wintypes.USHORT), ("usButtonData", wintypes.USHORT)]


class _BTNU(ctypes.Union):
    _anonymous_ = ("s",)
    _fields_ = [("ulButtons", wintypes.ULONG), ("s", _BTN)]


class RAWMOUSE(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("usFlags", wintypes.USHORT), ("u", _BTNU), ("ulRawButtons", wintypes.ULONG),
                ("lLastX", wintypes.LONG), ("lLastY", wintypes.LONG), ("ulExtraInformation", wintypes.ULONG)]


class RAWINPUT(ctypes.Structure):
    _fields_ = [("header", RAWINPUTHEADER), ("mouse", RAWMOUSE)]


class WNDCLASSW(ctypes.Structure):
    _fields_ = [("style", wintypes.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int), ("hInstance", wintypes.HINSTANCE), ("hIcon", wintypes.HICON),
                ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HBRUSH),
                ("lpszMenuName", wintypes.LPCWSTR), ("lpszClassName", wintypes.LPCWSTR)]


user32.DefWindowProcW.restype = LRESULT
user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.CreateWindowExW.restype = wintypes.HWND
user32.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
user32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]
user32.RegisterClassW.restype = wintypes.ATOM
user32.GetRawInputData.argtypes = [wintypes.HANDLE, wintypes.UINT, wintypes.LPVOID,
                                   ctypes.POINTER(wintypes.UINT), wintypes.UINT]
user32.GetRawInputData.restype = wintypes.UINT
user32.RegisterRawInputDevices.argtypes = [ctypes.POINTER(RAWINPUTDEVICE), wintypes.UINT, wintypes.UINT]
user32.RegisterRawInputDevices.restype = wintypes.BOOL
user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
user32.GetMessageW.restype = wintypes.BOOL
user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
user32.DispatchMessageW.restype = LRESULT
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.DestroyWindow.argtypes = [wintypes.HWND]
kernel32.GetModuleHandleW.restype = wintypes.HMODULE
kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
user32.MonitorFromPoint.restype = wintypes.HANDLE

MONITOR_DEFAULTTONEAREST = 2


class MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT), ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD)]


user32.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.POINTER(MONITORINFO)]


def is_touchpad(device: int) -> bool:
    return device == 0


def cursor_pos() -> tuple[int, int]:
    pt = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y


def near_screen_edge(x: int, y: int, margin: int = 2) -> bool:
    """True when (x, y) is within ``margin`` px of its monitor's edge, where the cursor gets
    stopped by the screen border instead of by the hand."""
    mi = MONITORINFO(cbSize=ctypes.sizeof(MONITORINFO))
    if not user32.GetMonitorInfoW(user32.MonitorFromPoint(wintypes.POINT(x, y), MONITOR_DEFAULTTONEAREST),
                                  ctypes.byref(mi)):
        return False
    r = mi.rcMonitor
    return x - r.left < margin or r.right - 1 - x < margin or y - r.top < margin or r.bottom - 1 - y < margin


class Packet(NamedTuple):
    t: float        # perf_counter seconds at WM_INPUT processing
    device: int     # hDevice (0 for Precision Touchpad and injected input)
    dx: int
    dy: int
    buttons: int    # usButtonFlags
    x: int = 0      # cursor position (physical screen pixels) when the packet was processed
    y: int = 0


class RawInputListener:
    """Collects mouse packets into ``self.packets`` (thread-safe deque) on a private thread."""

    def __init__(self, maxlen: int = 200_000):
        self.packets: deque[Packet] = deque(maxlen=maxlen)
        self.last_input = time.perf_counter()
        self._hwnd = None
        self._ready = threading.Event()
        self._error: str | None = None
        self._thread = threading.Thread(target=self._run, name="raw-input", daemon=True)
        self._wndproc = WNDPROC(self._proc)  # keep reference alive
        self._buf = RAWINPUT()
        self._pt = wintypes.POINT()

    def start(self) -> "RawInputListener":
        self._thread.start()
        self._ready.wait(5)
        if self._error:
            raise OSError(self._error)
        return self

    def stop(self) -> None:
        if self._hwnd:
            user32.PostMessageW(self._hwnd, WM_CLOSE, 0, 0)
        self._thread.join(2)

    def drain(self) -> list[Packet]:
        out = []
        pop = self.packets.popleft
        try:
            while True:
                out.append(pop())
        except IndexError:
            return out

    def _proc(self, hwnd, msg, wparam, lparam):
        if msg == WM_INPUT:
            size = wintypes.UINT(ctypes.sizeof(RAWINPUT))
            n = user32.GetRawInputData(lparam, RID_INPUT, ctypes.byref(self._buf), ctypes.byref(size),
                                       ctypes.sizeof(RAWINPUTHEADER))
            if n != 0xFFFFFFFF and self._buf.header.dwType == RIM_TYPEMOUSE:
                m = self._buf.mouse
                if not (m.usFlags & MOUSE_MOVE_ABSOLUTE):
                    now = time.perf_counter()
                    self.last_input = now
                    user32.GetCursorPos(ctypes.byref(self._pt))
                    self.packets.append(Packet(now, self._buf.header.hDevice or 0, m.lLastX, m.lLastY,
                                               m.usButtonFlags, self._pt.x, self._pt.y))
            return user32.DefWindowProcW(hwnd, msg, wparam, lparam)
        if msg == WM_CLOSE:
            rid = RAWINPUTDEVICE(1, 2, RIDEV_REMOVE, None)
            user32.RegisterRawInputDevices(ctypes.byref(rid), 1, ctypes.sizeof(RAWINPUTDEVICE))
            user32.DestroyWindow(hwnd)
            return 0
        if msg == WM_DESTROY:
            user32.PostQuitMessage(0)
            return 0
        return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def _run(self):
        hinst = kernel32.GetModuleHandleW(None)
        cls_name = f"TrueVectorRawInput{id(self)}"
        wc = WNDCLASSW(lpfnWndProc=self._wndproc, hInstance=hinst, lpszClassName=cls_name)
        if not user32.RegisterClassW(ctypes.byref(wc)):
            self._error = f"RegisterClassW failed ({ctypes.get_last_error()})"
            self._ready.set()
            return
        self._hwnd = user32.CreateWindowExW(0, cls_name, "TrueVector", 0, 0, 0, 0, 0, HWND_MESSAGE, None, hinst, None)
        rid = RAWINPUTDEVICE(1, 2, RIDEV_INPUTSINK, self._hwnd)
        if not self._hwnd or not user32.RegisterRawInputDevices(ctypes.byref(rid), 1, ctypes.sizeof(RAWINPUTDEVICE)):
            self._error = f"RegisterRawInputDevices failed ({ctypes.get_last_error()})"
            self._ready.set()
            return
        self._ready.set()
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.DispatchMessageW(ctypes.byref(msg))
