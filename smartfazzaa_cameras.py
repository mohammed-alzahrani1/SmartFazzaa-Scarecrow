"""Camera names and indices from the same Windows backend used for capture."""

from dataclasses import dataclass
import os
from pathlib import Path
import sys


@dataclass(frozen=True)
class Camera:
    index: int
    name: str
    identity: str
    api: str


def _media_foundation_cameras():
    import ctypes as c
    from uuid import UUID

    pointer = c.c_void_p
    uint = c.c_uint32
    result = c.c_long
    guid = c.c_ubyte * 16

    def from_uuid(value):
        return guid.from_buffer_copy(UUID(value).bytes_le)

    def native(dll, name, output, *args):
        fn = getattr(dll, name)
        fn.argtypes = args
        fn.restype = output
        return fn

    def method(obj, slot, output, *args):
        vtable = c.cast(obj, c.POINTER(c.POINTER(pointer))).contents
        return c.WINFUNCTYPE(output, pointer, *args)(vtable[slot])

    def check(hr, operation):
        if hr < 0:
            raise OSError(f"{operation} (0x{hr & 0xffffffff:08X})")

    def free(obj):
        if obj:
            method(obj, 2, uint)(obj)  # IUnknown::Release

    ole32 = c.WinDLL("ole32")
    mfplat = c.WinDLL("mfplat")
    mf = c.WinDLL("mf")
    initialize = native(ole32, "CoInitializeEx", result, pointer, uint)
    uninitialize = native(ole32, "CoUninitialize", None)
    task_free = native(ole32, "CoTaskMemFree", None, pointer)
    startup = native(mfplat, "MFStartup", result, uint, uint)
    shutdown = native(mfplat, "MFShutdown", result)
    attributes = native(mfplat, "MFCreateAttributes", result, c.POINTER(pointer), uint)
    enumerate_sources = native(mf, "MFEnumDeviceSources", result, pointer, c.POINTER(c.POINTER(pointer)), c.POINTER(uint))
    source_type = from_uuid("C60AC5FE-252A-478F-A0EF-BC8FA5F7CAD3")
    video_capture = from_uuid("8AC3587A-4AE7-42D8-99E0-0A6013EEF90F")
    friendly_name = from_uuid("60D0E559-52F8-4FA2-BBCE-ACDB34A8EC01")
    symbolic_link = from_uuid("58F0AAD8-22BF-4F8A-BB3D-D2C4978C6E2F")

    def text_attribute(device, key):
        address, length = pointer(), uint()
        get_string = method(device, 13, result, c.POINTER(guid), c.POINTER(pointer), c.POINTER(uint))
        try:
            hr = get_string(device, c.byref(key), c.byref(address), c.byref(length))
            return c.wstring_at(address, length.value) if hr >= 0 and address else ""
        finally:
            task_free(address)

    initialized = initialize(None, 0)
    # A host can already have selected another COM threading model.
    if initialized != -2147417850:  # RPC_E_CHANGED_MODE
        check(initialized, "CoInitializeEx")
    started = False
    opts, count, devices = pointer(), uint(), c.POINTER(pointer)()
    try:
        check(startup(0x00020070, 0), "MFStartup")
        started = True
        check(attributes(c.byref(opts), 1), "MFCreateAttributes")
        set_guid = method(opts, 24, result, c.POINTER(guid), c.POINTER(guid))
        check(set_guid(opts, c.byref(source_type), c.byref(video_capture)), "Set video source type")
        check(enumerate_sources(opts, c.byref(devices), c.byref(count)), "MFEnumDeviceSources")
        cameras = []
        for index in range(count.value):
            device = devices[index]
            name = text_attribute(device, friendly_name)
            identity = text_attribute(device, symbolic_link)
            if name and identity:
                cameras.append(Camera(index, name, identity, "msmf"))
        return cameras
    finally:
        for index in range(count.value if devices else 0):
            free(devices[index])
        task_free(c.cast(devices, pointer))
        free(opts)
        if started:
            shutdown()
        if initialized >= 0:
            uninitialize()


def discover_cameras():
    if sys.platform == "win32":
        return _media_foundation_cameras()
    if sys.platform.startswith("linux"):
        cameras = []
        for device in sorted(Path("/sys/class/video4linux").glob("video[0-9]*")):
            try:
                name = (device / "name").read_text().strip()
                if (device / "index").read_text().strip() != "0":
                    continue
            except OSError:
                continue
            identity = f"/dev/{device.name}"
            if name and Path(identity).exists():
                cameras.append(Camera(int(device.name[5:]), name, identity, "v4l2"))
        return cameras
    return []


def camo_state(cameras):
    """Distinguish an exposed video source from an installed application."""
    if any(camera.name.casefold().startswith("camo") for camera in cameras):
        return "camo_detected"
    if sys.platform != "win32":
        return "camo_not_found"

    import winreg

    root = r"Software\Microsoft\Windows\CurrentVersion\Uninstall"
    scopes = (
        (winreg.HKEY_CURRENT_USER, 0),
        (winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_64KEY),
        (winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_32KEY),
    )
    for hive, view in scopes:
        try:
            with winreg.OpenKey(hive, root, 0, winreg.KEY_READ | view) as apps:
                for i in range(winreg.QueryInfoKey(apps)[0]):
                    try:
                        name = winreg.EnumKey(apps, i)
                        with winreg.OpenKey(apps, name) as entry:
                            display_name, _ = winreg.QueryValueEx(entry, "DisplayName")
                        normalized = str(display_name).casefold()
                        if "camo studio" in normalized or normalized == "reincubate camo":
                            return "camo_installed"
                    except OSError:
                        continue
        except OSError:
            continue

    package_keys = (
        r"Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppModel\Repository\Packages",
        r"Software\Classes\ActivatableClasses\Package",
    )
    for path in package_keys:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path) as packages:
                for i in range(winreg.QueryInfoKey(packages)[0]):
                    package = winreg.EnumKey(packages, i).casefold()
                    if "camo" in package and ("reincubate" in package or "camostudio" in package):
                        return "camo_installed"
        except OSError:
            continue

    for folder in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")):
        if folder and (Path(folder) / "Camo Studio" / "Service" / "CamoService.exe").is_file():
            return "camo_driver"
    return "camo_not_found"
