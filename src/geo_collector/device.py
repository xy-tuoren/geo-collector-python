"""Direct uiautomator2 actions, raw ADB PNG observations and local OCR."""
from __future__ import annotations

import base64
import ctypes
import http.client
import io
from collections import OrderedDict
from copy import deepcopy
import hashlib
import logging
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import adbutils
import numpy as np
from PIL import Image
import uiautomator2 as u2

from .images import _image


class DeviceError(RuntimeError):
    """An observation or action cannot be performed safely."""


class LaunchForegroundError(DeviceError):
    """Launch was dispatched, but the foreground did not settle in time."""


class ForegroundUnavailable(DeviceError):
    """Android currently exposes no identifiable foreground window."""


class ObservationChanged(DeviceError):
    """Read-only snapshot crossed an app transition or a transient toast."""


class NotificationVisible(ObservationChanged):
    """Android can route a touch to a heads-up banner without changing focus."""


def _notification_covers(block, size, point=None):
    if not re.search(r"Window\{[^\n}]*\b(?:NotificationShade|HeadsUp)\b|ty=NOTIFICATION_SHADE\b", block):
        return False
    if re.search(r"\bisVisible=false\b|\bmHasSurface=false\b|\bmViewVisibility=0x[48]\b", block):
        return False
    match = re.search(r"touchable region=SkRegion\(([^\n]*)\)", block)
    if not match:
        return False
    rects = re.findall(r"\((-?\d+),(-?\d+),(-?\d+),(-?\d+)\)", match[1])
    for rect in rects:
        left, top, right, bottom = map(int, rect)
        if point is not None:
            if left <= point[0] < right and top <= point[1] < bottom:
                return True
        # Ignore a normal status strip and the narrow camera cutout.
        elif bottom > size[1] * .07 and right - left > size[0] * .25:
            return True
    return False


@dataclass
class Observation:
    png: bytes
    xml: str
    package: str
    activity: str
    logical_size: tuple[int, int]
    physical_size: tuple[int, int]
    version: str
    nodes: list[dict] = field(default_factory=list)
    texts: list[dict] = field(default_factory=list)
    reset_welcome: str | None = None  # Collector-derived receipt for this task’s observed reset.

    def __getattribute__(self, name: str):
        if name == "texts":
            d = object.__getattribute__(self, "__dict__")
            fn = d.get("_lazy_ocr")
            if fn is not None:
                del d["_lazy_ocr"]
                fn(self)
        return object.__getattribute__(self, name)

    def __setattr__(self, name: str, value):
        if name == "texts":
            object.__getattribute__(self, "__dict__").pop("_lazy_ocr", None)
        object.__setattr__(self, name, value)


def validate_geometry(logical_size, physical_size, rotation=0):
    for size in (logical_size, physical_size):
        if (len(size) != 2 or any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in size)
                or size[0] >= size[1]):
            raise DeviceError("仅支持尺寸有效的正常竖屏，横屏或异常视口已停止。")
    if rotation not in (0, 2):
        raise DeviceError("设备旋转不是正常竖屏，已停止。")
    ratio = (physical_size[0] / physical_size[1]) / (logical_size[0] / logical_size[1])
    if abs(ratio - 1) > 0.02:
        raise DeviceError("截图与UI窗口宽高比不匹配，不能可靠映射坐标。")


def map_point(point, source_size, target_size):
    """Map pixel coordinates without treating values below one as percentages."""
    validate_geometry(source_size, target_size)
    if (len(point) != 2 or any(isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) for n in point)
            or any(n < 0 or n >= size for n, size in zip(point, source_size))):
        raise DeviceError("坐标不在有效视口内，已拒绝操作。")
    return tuple(n * target / source for n, source, target in zip(point, source_size, target_size))


def physical_to_logical(point, physical_size, logical_size):
    return map_point(point, physical_size, logical_size)


def logical_to_physical(point, logical_size, physical_size):
    return map_point(point, logical_size, physical_size)


def map_bounds(bounds, source_size, target_size):
    """Map a rectangle, preserving both its first and last source pixels."""
    validate_geometry(source_size, target_size)
    if (len(bounds) != 4 or any(isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) for n in bounds)
            or not (0 <= bounds[0] < bounds[2] <= source_size[0] and 0 <= bounds[1] < bounds[3] <= source_size[1])):
        raise DeviceError("矩形不在有效视口内。")
    sx, sy = target_size[0] / source_size[0], target_size[1] / source_size[1]
    return (math.floor(bounds[0] * sx), math.floor(bounds[1] * sy),
            math.ceil(bounds[2] * sx), math.ceil(bounds[3] * sy))


def parse_nodes(xml: str) -> list[dict]:
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise DeviceError("UI层级XML无效。") from exc
    nodes = []
    for element in root.iter("node"):
        attributes = element.attrib
        if attributes.get("visible-to-user") == "false":
            continue
        match = re.fullmatch(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]", attributes.get("bounds", ""))
        if not match:
            continue
        bounds = tuple(map(int, match.groups()))
        if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
            continue
        node = {"text": attributes.get("text", ""), "description": attributes.get("content-desc", ""),
                "resource_id": attributes.get("resource-id", ""), "class_name": attributes.get("class", ""),
                "bounds": bounds, "clickable": attributes.get("clickable") == "true",
                "scrollable": attributes.get("scrollable") == "true", "package": attributes.get("package", ""),
                "focused": attributes.get("focused") == "true", "enabled": attributes.get("enabled", "true") == "true"}
        if attributes.get("selected") == "true":
            node["selected"] = True
        nodes.append(node)
    return nodes


def _png_size(png: bytes) -> tuple[int, int]:
    if not isinstance(png, bytes) or not png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise DeviceError("ADB没有返回原始PNG截图。")
    try:
        with Image.open(io.BytesIO(png)) as image:
            size = image.size
            image.verify()
    except (OSError, ValueError) as exc:
        raise DeviceError("ADB截图无法解码。") from exc
    return size


def _logical_geometry(info):
    size = (info.get("displayWidth"), info.get("displayHeight"))
    rotation = info.get("displayRotation")
    validate_geometry(size, size, rotation)
    return size, rotation


def _window_foreground(windows):
    match = re.search(r"mCurrentFocus=.*?\s([A-Za-z0-9._]+)/([A-Za-z0-9._$]+)", windows)
    if not match:
        match = re.search(r"mFocusedApp=[^\n]*?ActivityRecord\{[^\n]*?\su\d+\s+([A-Za-z0-9._]+)/([A-Za-z0-9._$]+)", windows)
    if not match:
        match = re.search(r"mResumeActivity:.*?\su\d+\s+([A-Za-z0-9._]+)/([A-Za-z0-9._$]+)", windows)
    if not match:
        match = re.search(r"^\s*Window #\d+ Window\{[^\n]*?\su\d+\s+([A-Za-z0-9._]+)/([A-Za-z0-9._$]*Activity[A-Za-z0-9._$]*)\}:", windows, re.MULTILINE)
    if not match:
        raise ForegroundUnavailable("无法确认系统当前前台应用。")
    package, activity = match.groups()
    return package, package + activity if activity.startswith(".") else activity


def _locked(trust, policy):
    trust_match = re.search(r"\bdeviceLocked=(true|false|1|0)\b", trust, re.IGNORECASE)
    trust_locked = trust_match.group(1).lower() in ("true", "1") if trust_match else None
    for pattern in (r"\bmShowingLockscreen=(true|false)\b", r"KeyguardServiceDelegate[\s\S]*?\bshowing=(true|false)\b", r"\bmIsShowing=(true|false)\b"):
        match = re.search(pattern, policy, re.IGNORECASE)
        if match:
            policy_locked = match.group(1).lower() == "true"
            return policy_locked or trust_locked if trust_locked is not None else policy_locked
    return trust_locked


_STATE_SEP = "__GEO_STATE_SEP__"
_COMPOUND_STATE_CMD = (
    f"dumpsys trust; printf '\\n{_STATE_SEP}\\n'; "
    f"dumpsys window policy; printf '\\n{_STATE_SEP}\\n'; "
    f"dumpsys window windows; printf '\\n{_STATE_SEP}\\n'; "
    f"dumpsys window displays"
)
_POST_STATE_CMD = (
    f"dumpsys window policy; printf '\\n{_STATE_SEP}\\n'; "
    f"dumpsys window displays"
)


def _input_method_shown(output: str) -> bool | None:
    match = re.search(r"\b(?:mInputShown|mIsInputViewShown)=(true|false)\b", output or "", re.IGNORECASE)
    if match:
        return match.group(1).lower() == "true"
    return None


def _parse_wm_size(output: str) -> tuple[int, int] | None:
    for pattern in (
        r"Override size:\s*(\d+)x(\d+)",
        r"Physical size:\s*(\d+)x(\d+)",
        r"\bcur=(\d+)x(\d+)\b",
        r"\binit=(\d+)x(\d+)\b",
    ):
        match = re.search(pattern, output)
        if match:
            return int(match.group(1)), int(match.group(2))
    return None


def _resolve_adb(adb):
    configured = adb or os.environ.get("GEO_COLLECT_ADB_PATH") or shutil.which("adb")
    if configured:
        return str(configured)
    sdk = os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT")
    sdk = Path(sdk) if sdk else Path.home() / "Library/Android/sdk"
    candidate = sdk / "platform-tools" / ("adb.exe" if os.name == "nt" else "adb")
    if candidate.is_file():
        return str(candidate)
    try:
        return adbutils.adb_path()
    except adbutils.AdbError as error:
        raise DeviceError("找不到 ADB。请安装 Android Platform-Tools 并把 adb 加入 PATH，或用 --adb 指定路径。") from error


def rapidocr_params() -> dict[str, object]:
    """Return CPU-friendly ONNXRuntime/RapidOCR settings that avoid Windows hybrid-core stalls."""
    threads = min(4, max(1, (os.cpu_count() or 4) // 2))
    return {
        "Global.use_cls": False,
        "Global.max_side_len": 1600,
        "EngineConfig.onnxruntime.enable_cpu_mem_arena": True,
        "EngineConfig.onnxruntime.intra_op_num_threads": threads,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    }


_SHARED_OCR = None


def get_rapidocr():
    """Return a shared process-wide RapidOCR singleton so Device, ROI OCR, and extract share one ONNX session."""
    global _SHARED_OCR
    if _SHARED_OCR is None:
        from rapidocr import RapidOCR
        from rapidocr.utils.log import logger
        logger.setLevel(logging.WARNING)
        for handler in logger.handlers:
            handler.setLevel(logging.WARNING)
        try:
            _SHARED_OCR = RapidOCR(params=rapidocr_params())
        except TypeError:
            _SHARED_OCR = RapidOCR()
    return _SHARED_OCR


def decode_raw_screencap(raw: bytes) -> bytes | None:
    """Convert raw Android `screencap` (RGBA_8888) framebuffer output into lossless PNG on host CPU.

    Returns None for unsupported pixel formats or malformed payloads so callers can cleanly
    fall back to `screencap -p`. Pixels are bit-identical to device-encoded `screencap -p`.
    """
    if not isinstance(raw, (bytes, bytearray)) or len(raw) < 16:
        return None
    w, h, fmt = struct.unpack_from("<3I", raw, 0)
    # Android PixelFormat::RGBA_8888 == 1; guard against bogus headers.
    if fmt != 1 or not (0 < w <= 8192 and 0 < h <= 8192):
        return None
    payload_len = w * h * 4
    header_len = len(raw) - payload_len
    if header_len not in (12, 16):
        return None
    if header_len == 16 and struct.unpack_from("<I", raw, 12)[0] not in (0, 1, 2):
        return None
    try:
        rgba = Image.frombuffer("RGBA", (w, h), memoryview(raw)[header_len:], "raw", "RGBA", 0, 1)
        rgb = rgba.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="PNG", compress_level=1)
        return buf.getvalue()
    except Exception:
        return None


def _set_windows_active_state(active: bool) -> None:
    """Prevent Windows idle/EcoQoS throttling while a batch is actively running."""
    if sys.platform != "win32":
        return
    try:
        # ES_CONTINUOUS (0x80000000) | ES_SYSTEM_REQUIRED (0x00000001)
        flags = 0x80000001 if active else 0x80000000
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def _is_transient_transport_error(exc: BaseException) -> bool:
    """Return True for recoverable ADB/u2 HTTP socket drops (never for DeviceError)."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    for _ in range(5):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        if isinstance(cur, DeviceError):
            return False
        if isinstance(cur, (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError, ConnectionAbortedError)):
            return True
        if type(cur).__name__ in {"RemoteDisconnected", "ProtocolError", "ConnectionError", "ReadTimeout", "ConnectTimeout"}:
            return True
        cur = cur.__cause__ or cur.__context__
    return False


_ADB_IME_TOKENS = ("AdbKeyboard", "FastInputIME")
_REBINDABLE_IME_BROADCASTS = ("ADB_KEYBOARD_CLEAR_TEXT", "ADB_KEYBOARD_INPUT_TEXT")


def _is_adb_ime(ime: str | None) -> bool:
    text = str(ime or "")
    return any(token in text for token in _ADB_IME_TOKENS)


def _is_unbound_ime_error(exc: BaseException) -> bool:
    """True only when AdbKeyboard failed to receive a broadcast before text was entered."""
    cls = type(exc).__name__
    msg = str(exc)
    if cls == "InputIMEError":
        return True
    if any(token in msg for token in _REBINDABLE_IME_BROADCASTS):
        return True
    return cls == "AdbBroadcastError" and "ADB_KEYBOARD_HIDE" not in msg


class Device:
    def __init__(self, serial=None, adb=None):
        self.adb = _resolve_adb(adb)
        lines = self._adb("devices", "-l").decode("utf-8", errors="replace").splitlines()[1:]
        devices = {parts[0]: parts[1] for line in lines if len(parts := line.split()) >= 2}
        ready = [item for item, state in devices.items() if state == "device"]
        if serial is not None and devices.get(serial) != "device":
            raise DeviceError("指定手机未连接或尚未授权ADB。")
        if serial is None and len(ready) != 1:
            raise DeviceError(f"已授权设备数量为{len(ready)}，请通过--serial明确选择手机。")
        self.serial = serial or ready[0]
        self._device = u2.connect(self.serial)
        self._device.settings["wait_timeout"] = 2.0
        self._device.settings["max_depth"] = 70
        self._device.jsonrpc.setConfigurator({"waitForIdleTimeout": 0, "waitForSelectorTimeout": 0})
        self._ocr = None
        self._ocr_cache = OrderedDict()
        self._versions = {}
        self._last_geometry = None
        self._last_window = None
        self._last_wm_size = None
        self._adb_device = getattr(self._device, "_adb_device", None) or getattr(self._device, "adb_device", None)
        self._raw_screencap = self._adb_device is not None
        self._fast_screencap = self._adb_device is not None
        self._fast_probe = self._adb_device is not None
        self._compound_state = self._adb_device is not None
        self._closed = False
        _set_windows_active_state(True)

    def _adb(self, *args):
        try:
            return subprocess.run([self.adb, *args], check=True, capture_output=True, timeout=20).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            raise DeviceError("ADB命令失败；请检查设备连接和ADB路径。") from exc

    def _open(self):
        if self._closed:
            raise DeviceError("设备连接已关闭。")

    def _reconnect(self) -> None:
        """Re-establish the uiautomator2 HTTP client after a transient socket reset."""
        self._open()
        self._device = u2.connect(self.serial)
        self._device.settings["wait_timeout"] = 2.0
        self._device.settings["max_depth"] = 70
        self._device.jsonrpc.setConfigurator({"waitForIdleTimeout": 0, "waitForSelectorTimeout": 0})
        self._adb_device = getattr(self._device, "_adb_device", None) or getattr(self._device, "adb_device", None)
        self._raw_screencap = self._adb_device is not None
        self._fast_screencap = self._adb_device is not None
        self._fast_probe = self._adb_device is not None
        self._compound_state = self._adb_device is not None

    def _with_readonly_reconnect(self, fn):
        """Retry a strictly read-only or idempotent pre-action call once after a transient socket drop."""
        try:
            return fn()
        except DeviceError:
            raise
        except Exception as exc:
            if not _is_transient_transport_error(exc):
                raise
            self._reconnect()
            return fn()

    def _shell(self, *args, retry: bool = True):
        call = lambda: self._device.shell(list(args), timeout=10)
        result = self._with_readonly_reconnect(call) if retry else call()
        if getattr(result, "exit_code", 0) != 0:
            raise DeviceError("无法读取Android系统状态。")
        return str(getattr(result, "output", result) or "")

    def foreground(self):
        self._open()
        windows = self._shell("dumpsys", "window", "windows")
        try:
            return _window_foreground(windows)
        except ForegroundUnavailable:
            return _window_foreground(self._shell("dumpsys", "window", "displays"))

    def notification_intercepted(self, started, expected, other):
        """Read only the system server's transition markers. Never persist notification data."""
        now = time.time()
        if (type(started) not in (float, int) or not 0 <= now - started <= 3600
                or not other or not expected or other == expected):
            return False
        try:
            pid = self._shell("pidof", "system_server").strip()
            before = time.time()
            ms = self._shell("date", "+%s%3N").strip()
            after = time.time()
            if not pid.isdecimal() or not re.fullmatch(r"\d{13}", ms) or not 0 <= after - before <= .25:
                return False
            dispatch = started + int(ms) / 1000 - (before + after) / 2
            stream = self._shell("logcat", "-b", "events", "-d", "-v", "epoch", "--pid=" + pid,
                                 "-T", f"{dispatch:.3f}", "notification_clicked:I",
                                 "wm_pause_activity:I", "wm_set_resumed_activity:I", "*:S")
        except (DeviceError, OSError, ValueError):
            return False
        events = []
        for line in stream.splitlines():
            m = re.match(r"\s*(\d+\.\d+)\s+(\d+)\s+\d+\s+I\s+(\w+)\s*:\s*(.*)", line)
            if m and m[2] == pid and 0 <= (elapsed := float(m[1]) - dispatch) <= 1.25:
                events.append((elapsed, m[3], m[4]))
        clicks = [row for row in events if row[1] == "notification_clicked"]
        paused = next((row for row in events if row[1] == "wm_pause_activity"), None)
        resumed = next((row for row in events if row[1] == "wm_set_resumed_activity"), None)
        return bool(len(clicks) == 1 and paused and resumed
                    and clicks[0][2].startswith(f"[0|{other}|")
                    and re.match(r"\[0,\d+," + re.escape(expected) + "/", paused[2])
                    and resumed[2].startswith(f"[0,{other}/")
                    and paused[0] <= resumed[0] and abs(paused[0] - clicks[0][0]) <= .25
                    and abs(resumed[0] - clicks[0][0]) <= .25)

    def screenshot(self):
        self._open()
        png = None
        if self._raw_screencap and self._adb_device is not None:
            try:
                raw = self._adb_device.shell("screencap", encoding=None)
                decoded = decode_raw_screencap(raw)
                if decoded is not None:
                    png = decoded
                else:
                    self._raw_screencap = False
            except Exception:
                self._raw_screencap = False
        if png is None and self._fast_screencap and self._adb_device is not None:
            try:
                raw = self._adb_device.shell("screencap -p", encoding=None)
                if isinstance(raw, bytes) and raw.startswith(b"\x89PNG\r\n\x1a\n"):
                    png = raw
                else:
                    self._fast_screencap = False
            except Exception:
                self._fast_screencap = False
        if png is None:
            png = self._adb("-s", self.serial, "exec-out", "screencap", "-p")
        _png_size(png)
        return png

    def probe_image(self):
        """Fast read-only frame probe for settle detection; never saved as final PNG."""
        self._open()
        if self._fast_probe:
            rgb = None
            try:
                take = getattr(getattr(self._device, "jsonrpc", None), "takeScreenshot", None)
                if callable(take):
                    raw_b64 = take(1, 90)
                    if isinstance(raw_b64, str) and raw_b64:
                        with Image.open(io.BytesIO(base64.b64decode(raw_b64))) as image:
                            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
                if rgb is None:
                    bgr = self._device.screenshot(format="opencv")
                    if getattr(bgr, "ndim", 0) == 3 and bgr.shape[2] == 3:
                        rgb = bgr[:, :, ::-1]
                if rgb is not None and rgb.ndim == 3 and rgb.shape[2] == 3:
                    if self._last_geometry is None or (rgb.shape[1], rgb.shape[0]) == tuple(self._last_geometry[1]):
                        return rgb
                self._fast_probe = False
            except Exception:
                self._fast_probe = False
        return self.screenshot()

    def _state(self, expected_package=None, *, post_check=False, tap_point=None):
        self._open()
        info = self._with_readonly_reconnect(lambda: self._device.info)
        logical_size, rotation = _logical_geometry(info)
        if not info.get("screenOn"):
            raise DeviceError("手机屏幕未点亮；请解锁后继续。")
        if post_check and self._compound_state and expected_package is None:
            try:
                post = self._shell("sh", "-c", _POST_STATE_CMD)
                parts = post.split(_STATE_SEP)
                if len(parts) == 2:
                    post_policy, post_displays = parts
                    post_locked = _locked("", post_policy)
                    if post_locked is True:
                        raise DeviceError("手机仍被锁定或无法证明已解锁，已停止UI操作。")
                    if post_locked is False:
                        package, activity = _window_foreground(post_displays)
                        return logical_size, rotation, package, activity
            except ForegroundUnavailable:
                pass
            except DeviceError:
                raise
            except Exception:
                pass
        trust = policy = windows = displays = None
        self._last_wm_size = None
        if self._compound_state:
            try:
                combined = self._shell("sh", "-c", _COMPOUND_STATE_CMD)
                parts = combined.split(_STATE_SEP)
                if len(parts) == 5:
                    trust, policy, windows, displays, wm_out = parts
                    self._last_wm_size = _parse_wm_size(wm_out) or _parse_wm_size(displays)
                elif len(parts) == 4:
                    trust, policy, windows, fourth = parts
                    displays = fourth if ("Display:" in fourth or "mCurrentFocus=" in fourth or "mFocusedApp=" in fourth) else None
                    self._last_wm_size = _parse_wm_size(fourth)
                else:
                    self._compound_state = False
            except Exception:
                self._compound_state = False
        if windows is None:
            trust = self._shell("dumpsys", "trust")
            policy = self._shell("dumpsys", "window", "policy")
            windows = self._shell("dumpsys", "window", "windows")
        locked = _locked(trust, policy)
        if locked is not False:
            raise DeviceError("手机仍被锁定或无法证明已解锁，已停止UI操作。")
        try:
            package, activity = _window_foreground(f"{displays}\n{windows}" if displays else windows)
        except ForegroundUnavailable:
            if displays is None:
                package, activity = _window_foreground(self._shell("dumpsys", "window", "displays"))
            else:
                raise
        for block in re.split(r"(?=\s*Window #\d+ Window\{)", windows):
            if package + "/" in block and re.search(r"(?:mWindowingMode|windowingMode)=(?:[3456]\b|split|freeform|multi-window)", block):
                raise DeviceError("前台应用处于分屏或浮窗布局，已停止UI操作。")
            if (tap_point is not None or expected_package is None) and _notification_covers(block, logical_size, tap_point):
                raise NotificationVisible("系统通知遮挡了当前页面或点击位置，未执行操作。")
        if expected_package is not None and package != expected_package:
            raise DeviceError(f"前台应用不匹配：预期{expected_package}，实际{package}；未执行操作。")
        return logical_size, rotation, package, activity

    def observe(self, ocr=False):
        changes = 0
        transport_retries = 0
        for attempt in range(13):
            try:
                return self._observe_once(ocr)
            except NotificationVisible:
                if attempt == 12:
                    raise
                time.sleep(.5)
            except ObservationChanged:
                changes += 1
                if changes == 3 or attempt == 12:
                    raise
                time.sleep(.2)
            except Exception as exc:
                if not _is_transient_transport_error(exc) or transport_retries >= 2 or attempt == 12:
                    raise
                transport_retries += 1
                self._reconnect()
                time.sleep(.25)

    def _observe_once(self, ocr=False):
        logical_size, rotation, package, activity = self._state()
        # Capture UI hierarchy strictly before screenshot so png is never older than xml.
        xml = self._device.dump_hierarchy(compressed=False, pretty=False, max_depth=70)
        nodes = parse_nodes(xml)
        if any(node["package"] == "com.android.systemui" and node["resource_id"].split("/")[-1] in {
                "expandableNotificationRow", "status_bar_latest_event_content", "notification_main_column"
        } for node in nodes):
            raise NotificationVisible("页面被系统通知遮挡，等待通知移开。")
        png = self.screenshot()
        physical_size = _png_size(png)
        validate_geometry(logical_size, physical_size, rotation)
        if not any(node["package"] == package for node in nodes):
            raise ObservationChanged("UI层级不属于前台应用，已拒绝混用不同页面的观察。")
        after_size, after_rotation, after_package, after_activity = self._state(post_check=True)
        if (logical_size, rotation, package, activity) != (after_size, after_rotation, after_package, after_activity):
            raise ObservationChanged("读取截图和层级期间设备页面或尺寸发生变化，请重新观察。")
        if package not in self._versions:
            self._versions[package] = str(self._device.app_info(package).get("versionName") or "unknown")
        observation = Observation(png, xml, package, activity, logical_size, physical_size, self._versions[package], nodes)
        self._last_geometry = (logical_size, physical_size, rotation)
        self._last_window = (package, activity)
        if ocr == "lazy":
            object.__setattr__(observation, "_lazy_ocr", self.recognize)
        elif ocr:
            self.recognize(observation)
        return observation

    @staticmethod
    def _status_bar_px(observation) -> int:
        lw, lh = observation.logical_size
        pw, ph = observation.physical_size
        bottom = max(
            (n["bounds"][3] for n in observation.nodes
             if n.get("package") == "com.android.systemui" and n["bounds"][1] == 0
             and 0 < n["bounds"][3] <= lh * .08 and n["bounds"][2] - n["bounds"][0] >= lw * .8),
            default=0,
        )
        return min(ph // 10, math.ceil(bottom * ph / lh)) if bottom > 0 else 0

    def recognize(self, observation):
        self._open()
        if _png_size(observation.png) != observation.physical_size:
            raise DeviceError("OCR截图尺寸与观察记录不一致。")
        raw_key = hashlib.blake2b(observation.png, digest_size=16).digest()
        if raw_key in self._ocr_cache:
            self._ocr_cache.move_to_end(raw_key)
            observation.texts = deepcopy(self._ocr_cache[raw_key])
            return observation.texts
        status_px = self._status_bar_px(observation)
        rgb_arr = None
        body_key = None
        if status_px > 0:
            rgb_arr = np.asarray(_image(observation.png))
            body_digest = hashlib.blake2b(memoryview(rgb_arr[status_px:]), digest_size=16).digest()
            body_key = (rgb_arr.shape, status_px, body_digest)
            if body_key in self._ocr_cache:
                self._ocr_cache.move_to_end(body_key)
                observation.texts = deepcopy(self._ocr_cache[body_key])
                self._ocr_cache[raw_key] = deepcopy(observation.texts)
                while len(self._ocr_cache) > 16:
                    self._ocr_cache.popitem(last=False)
                return observation.texts
        if self._ocr is None:
            self._ocr = get_rapidocr()
        is_rapidocr = getattr(type(self._ocr), "__module__", "").startswith("rapidocr")
        if is_rapidocr and rgb_arr is None:
            rgb_arr = np.asarray(_image(observation.png))
        ocr_input = rgb_arr if (is_rapidocr and rgb_arr is not None) else observation.png
        result = self._ocr(ocr_input, use_det=True, use_cls=False, use_rec=True, text_score=0.5)
        boxes, texts, scores = (getattr(result, key, None) for key in ("boxes", "txts", "scores"))
        observation.texts = []
        if texts is None:
            self._ocr_cache[raw_key] = []
            if body_key is not None:
                self._ocr_cache[body_key] = []
            while len(self._ocr_cache) > 16:
                self._ocr_cache.popitem(last=False)
            return observation.texts
        if boxes is None or scores is None or not len(boxes) == len(texts) == len(scores):
            raise DeviceError("OCR文本与定位结果不完整。")
        width, height = observation.physical_size
        for box, text, score in zip(boxes, texts, scores):
            confidence = float(score)
            coordinates = [(float(point[0]), float(point[1])) for point in box]
            if (not math.isfinite(confidence) or confidence < 0.5 or confidence > 1 or not coordinates
                    or any(not math.isfinite(value) for point in coordinates for value in point)):
                continue
            xs, ys = zip(*coordinates)
            bounds = (max(0, math.floor(min(xs))), max(0, math.floor(min(ys))), min(width, math.ceil(max(xs))), min(height, math.ceil(max(ys))))
            if bounds[0] < bounds[2] and bounds[1] < bounds[3]:
                observation.texts.append({"text": str(text), "confidence": confidence, "bounds": bounds})
        self._ocr_cache[raw_key] = deepcopy(observation.texts)
        if body_key is not None:
            # Exclude noisy system status bar tokens when replaying body-identical frames.
            self._ocr_cache[body_key] = deepcopy([item for item in observation.texts if item["bounds"][1] >= status_px])
        while len(self._ocr_cache) > 16:
            self._ocr_cache.popitem(last=False)
        return observation.texts

    def _guard(self, expected_package, *, tap_point=None):
        if not isinstance(expected_package, str) or not re.fullmatch(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+", expected_package):
            raise DeviceError("必须明确提供预期应用包名。")
        logical_size, rotation, package, activity = self._state(expected_package, tap_point=tap_point)
        if self._last_window is not None and self._last_window != (package, activity):
            raise DeviceError("同一应用的页面已切换，请重新观察再操作。")
        if self._last_wm_size is not None:
            physical_size = self._last_wm_size
            validate_geometry(logical_size, physical_size, rotation)
            geometry = (logical_size, physical_size, rotation)
            if self._last_geometry is not None and self._last_geometry != geometry:
                raise DeviceError("设备尺寸或旋转已变化，请重新观察再定位，未执行操作。")
            return logical_size
        physical_size = _png_size(self.screenshot())
        validate_geometry(logical_size, physical_size, rotation)
        geometry = (logical_size, physical_size, rotation)
        if self._last_geometry is not None and self._last_geometry != geometry:
            raise DeviceError("设备尺寸或旋转已变化，请重新观察再定位，未执行操作。")
        # Recheck focus after the screenshot; never use ADB as an input fallback.
        if self.foreground() != (package, activity):
            raise DeviceError("操作前前台应用发生变化，未执行操作。")
        return logical_size

    def _current_foreground(self, timeout=2.0):
        deadline = time.monotonic() + timeout
        while True:
            try:
                return self.foreground()
            except ForegroundUnavailable:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(.25, remaining))

    @staticmethod
    def _action_point(point, size):
        mapped = map_point(point, size, size)
        rounded = tuple(round(value) for value in mapped)
        if any(value >= limit for value, limit in zip(rounded, size)):
            raise DeviceError("舍入后的操作坐标超出窗口。")
        return rounded

    def _hierarchy_ready(self, package: str) -> bool:
        """Confirm target package UI hierarchy has mounted (EMUI/Honor registers window focus before first frame)."""
        dump = getattr(self._device, "dump_hierarchy", None)
        if not callable(dump):
            return True
        try:
            try:
                raw_xml = dump(compressed=False, pretty=False, max_depth=32)
            except TypeError:
                raw_xml = dump()
            return any(n.get("package") == package for n in parse_nodes(raw_xml))
        except Exception:
            return False

    def launch(self, package, restart=False):
        if not re.fullmatch(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+", package):
            raise DeviceError("应用包名无效。")
        self._guard(self._current_foreground()[0])
        if restart:
            self._device.app_stop(package)
        deadline = time.monotonic() + 20.0
        # u2's wait checks a process ID and may time out even when Android has
        # opened the target. Dispatch once and wait on both window focus and UI tree readiness.
        self._with_readonly_reconnect(lambda: self._device.app_start(package, wait=False, use_monkey=False))
        transport_retries = 0
        while True:
            try:
                if self.foreground()[0] == package and self._hierarchy_ready(package):
                    return
            except ForegroundUnavailable:
                pass  # Window focus may briefly be empty during app switching.
            except Exception as exc:
                if _is_transient_transport_error(exc) and transport_retries < 2:
                    transport_retries += 1
                    self._reconnect()
                else:
                    raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LaunchForegroundError("应用启动后前台不匹配，未执行后续操作。")
            time.sleep(min(.5, remaining))

    def tap(self, point, expected_package):
        size = self._guard(expected_package, tap_point=point)
        self._device.click(*self._action_point(point, size))

    def input_editor(self, text, *, expected_package, editor):
        """Write once to a verified native editor. Android may focus it during setText."""
        resource = editor.get("resource_id") or ""
        if (not isinstance(text, str) or not text or editor.get("package") != expected_package
                or not resource.startswith(expected_package + ":id/") or not editor.get("enabled")
                or editor.get("class_name") != "android.widget.EditText"):
            raise DeviceError("无法核对原生输入框身份，未输入文本。")
        self._guard(expected_package)
        target = self._device(packageName=expected_package, resourceId=resource, enabled=True,
                              className=editor["class_name"])
        if target.count != 1:
            raise DeviceError("原生输入框不能唯一定位，未修改草稿。")
        info = target.info
        bounds = tuple((info.get("bounds") or {}).get(k) for k in ("left", "top", "right", "bottom"))
        if (bounds != tuple(editor["bounds"]) or info.get("focused") != editor.get("focused")
                or (info.get("text") or "") != (editor.get("text") or "")):
            raise DeviceError("原生输入框或原有文本已变化，未修改草稿。")
        try:
            target.set_text(text)
        except Exception as error:
            raise DeviceError(f"输入结果待回读，不自动重复输入（{type(error).__name__}）。") from error

    def _pick_system_ime(self, preferred: str | None = None) -> str | None:
        if preferred and not _is_adb_ime(preferred):
            return preferred
        for args in (("ime", "list", "-s"), ("ime", "list", "-s", "-a")):
            try:
                output = self._shell(*args, retry=False)
            except Exception:
                continue
            for line in str(output or "").splitlines():
                candidate = line.strip()
                if candidate and "/" in candidate and not _is_adb_ime(candidate):
                    return candidate
        return None

    def _rebind_input_ime(self, fallback_ime: str | None = None) -> None:
        """Force Android's InputMethodManagerService to re-bind AdbKeyboard.

        On MIUI/HyperOS, killing AdbKeyboard leaves default_input_method set to
        AdbKeyboard while mBoundToMethod=false. uiautomator2.set_input_ime(True)
        returns early when current_ime() already matches, so switching away to a
        real system IME (or disabling AdbKeyboard) first forces a fresh bind.
        """
        other = self._pick_system_ime(fallback_ime)
        try:
            if other:
                self._shell("ime", "set", other, retry=False)
            else:
                self._device.set_input_ime(False)
        except Exception:
            try:
                self._device.set_input_ime(False)
            except Exception:
                pass
        time.sleep(0.25)
        self._device.set_input_ime(True)
        time.sleep(0.25)

    def input_text(self, text, expected_package, clear=True, *, prefer_accessibility=False):
        if not isinstance(text, str) or not text or not isinstance(clear, bool):
            raise DeviceError("输入文本不能为空，clear必须是布尔值。")
        self._guard(expected_package)
        if prefer_accessibility:
            try:
                target = self._device(packageName=expected_package, className="android.widget.EditText", focused=True)
                if not getattr(target, "exists", False):
                    target = self._device(packageName=expected_package, className="android.widget.EditText")
                if not getattr(target, "exists", False):
                    target = self._device(className="android.widget.EditText", focused=True)
                if getattr(target, "exists", False):
                    target.set_text(text)
                    return
            except Exception:
                pass
        if clear:
            # Pre-clear via Accessibility ACTION_SET_TEXT before switching to AdbKeyboard:
            # on Android 14 / MIUI EditTexts (e.g. Douyin search), send_keys(clear=True) can
            # fail to delete existing query text when the caret starts at index 0.
            try:
                target = self._device(packageName=expected_package, className="android.widget.EditText", focused=True)
                if not getattr(target, "exists", False):
                    target = self._device(packageName=expected_package, className="android.widget.EditText")
                if not getattr(target, "exists", False):
                    focused_target = self._device(packageName=expected_package, focused=True)
                    if getattr(focused_target, "exists", False) and getattr(focused_target, "count", 1) == 1:
                        target = focused_target
                if getattr(target, "exists", False):
                    target.set_text("")
            except Exception:
                pass
        original_ime = self._device.current_ime()
        stuck_on_adb_ime = _is_adb_ime(original_ime)
        restore_ime = original_ime if not stuck_on_adb_ime else (self._pick_system_ime() or original_ime)
        primary_error = None
        try:
            for attempt in range(4):
                if attempt == 0 and not stuck_on_adb_ime:
                    self._device.set_input_ime(True)
                else:
                    self._rebind_input_ime(restore_ime)
                if self.foreground()[0] != expected_package:
                    raise DeviceError("输入法准备后前台应用发生变化，未输入文本。")
                try:
                    self._device.send_keys(text, clear=clear)
                    break
                except Exception as exc:
                    if attempt < 3 and _is_unbound_ime_error(exc):
                        continue
                    raise
        except Exception as exc:
            primary_error = exc
            raise
        finally:
            try:
                target_ime = restore_ime if (restore_ime and not _is_adb_ime(restore_ime)) else original_ime
                if target_ime and self._device.current_ime() != target_ime:
                    self._shell("ime", "set", target_ime, retry=False)
            except Exception as exc:
                if primary_error:
                    primary_error.add_note("恢复原输入法失败；输入操作没有重放。")
                else:
                    raise DeviceError("文本输入已执行，但恢复原输入法失败；不要重复输入。") from exc

    def clear_text(self, expected_package):
        """Clear an EditText in-place without submitting or switching apps."""
        self._guard(expected_package)
        try:
            target = self._device(packageName=expected_package, className="android.widget.EditText", focused=True)
            if not getattr(target, "exists", False):
                target = self._device(packageName=expected_package, className="android.widget.EditText")
            if not getattr(target, "exists", False):
                focused_target = self._device(packageName=expected_package, focused=True)
                if getattr(focused_target, "exists", False) and getattr(focused_target, "count", 1) == 1:
                    target = focused_target
            if getattr(target, "exists", False):
                target.set_text("")
                if not str((target.info or {}).get("text") or ""):
                    return
        except Exception:
            pass
        original_ime = self._device.current_ime()
        stuck_on_adb_ime = _is_adb_ime(original_ime)
        restore_ime = original_ime if not stuck_on_adb_ime else (self._pick_system_ime() or original_ime)
        primary_error = None
        try:
            for attempt in range(4):
                if attempt == 0 and not stuck_on_adb_ime:
                    self._device.set_input_ime(True)
                else:
                    self._rebind_input_ime(restore_ime)
                if self.foreground()[0] != expected_package:
                    raise DeviceError("清空文本准备后前台应用发生变化，未清空。")
                try:
                    self._device.clear_text()
                    break
                except Exception as exc:
                    if attempt < 3 and _is_unbound_ime_error(exc):
                        continue
                    raise
        except Exception as exc:
            primary_error = exc
            raise
        finally:
            try:
                target_ime = restore_ime if (restore_ime and not _is_adb_ime(restore_ime)) else original_ime
                if target_ime and self._device.current_ime() != target_ime:
                    self._shell("ime", "set", target_ime, retry=False)
            except Exception as exc:
                if primary_error:
                    primary_error.add_note("恢复原输入法失败；清空操作没有重放。")
                else:
                    raise DeviceError("清空文本已执行，但恢复原输入法失败。") from exc

    def press(self, key, expected_package):
        if key not in {"back", "enter", "home", "recent", "search", "delete", "menu"}:
            raise DeviceError("不支持此导航按键。")
        self._guard(expected_package)
        self._device.press(key)

    def keyboard_visible(self) -> bool:
        self._open()
        try:
            output = self._shell("dumpsys", "input_method")
        except Exception:
            return False
        return _input_method_shown(output) is True

    def hide_keyboard(self, expected_package: str) -> bool:
        """Dismiss an open soft keyboard safely without leaving the expected app."""
        self._guard(expected_package)
        if not self.keyboard_visible():
            return False
        self._device.press("back")
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            if not self.keyboard_visible():
                break
            time.sleep(0.15)
        if self.foreground()[0] != expected_package:
            raise DeviceError("收起软键盘后前台应用发生变化，已停止操作。")
        return True

    def swipe(self, start, end, duration=0.4, *, expected_package):
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or not 0.05 <= duration <= 5:
            raise DeviceError("滑动时长必须在0.05到5秒之间。")
        size = self._guard(expected_package)
        self._device.swipe(*self._action_point(start, size), *self._action_point(end, size), duration=duration)

    def close(self):
        # uiautomator2's HTTP service is device-owned/shared. Closing this handle
        # must not stop another user's service, app, or screen power state.
        self._closed = True
        self._ocr = None
        self._ocr_cache.clear()
        _set_windows_active_state(False)
