"""DirectShow video-input monikers in the same order CAP_DSHOW uses.

GetDisplayName reads the symbolic link without binding an input filter or
starting a stream. Keep only a model identifier and a digest so USB paths
and serial numbers never enter logs, local configuration or HTTP.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import os
import re
from uuid import UUID


def device_key(name: str) -> str:
    """Canonical, non-reversible key for a DirectShow display name."""
    name = name.casefold()
    model = re.search(r"vid_([0-9a-f]{4})&pid_([0-9a-f]{4})", name)
    prefix = f"{model[1]}:{model[2]}/" if model else ""
    return prefix + hashlib.sha256(name.encode()).hexdigest()[:16]


def _method(obj: ct.c_void_p, slot: int, *args: type):
    """Bind a COM method with its exact STDMETHODCALLTYPE signature."""
    vtable = ct.cast(obj, ct.POINTER(ct.POINTER(ct.c_void_p))).contents
    return ct.WINFUNCTYPE(ct.c_long, ct.c_void_p, *args)(vtable[slot])


def _release(obj: ct.c_void_p) -> None:
    if obj:
        _method(obj, 2)(obj)  # IUnknown::Release


def video_inputs() -> dict[int, str]:
    if os.name != "nt":
        return {}
    ptr = ct.c_void_p
    out = ct.POINTER(ptr)
    ole = ct.WinDLL("ole32")
    ole.CoInitializeEx.argtypes = [ptr, ct.c_ulong]
    ole.CoCreateInstance.argtypes = [ptr, ptr, ct.c_ulong, ptr, out]
    ole.CreateBindCtx.argtypes = [ct.c_ulong, out]
    ole.CoTaskMemFree.argtypes = [ptr]
    ole.CoTaskMemFree.restype = None
    ole.CoUninitialize.restype = None
    hr = ole.CoInitializeEx(None, 2)
    if hr < 0 and hr != -2147417850:  # RPC_E_CHANGED_MODE: caller already initialized COM.
        return {}
    factory, items, context = ptr(), ptr(), ptr()
    try:
        clsid = UUID("62be5d10-60eb-11d0-bd3b-00a0c911ce86").bytes_le  # SystemDeviceEnum
        iid = UUID("29840822-5b84-11d0-bd3b-00a0c911ce86").bytes_le  # ICreateDevEnum
        category = UUID("860bb310-5d01-11d0-bd3b-00a0c911ce86").bytes_le  # VideoInputDeviceCategory
        if ole.CoCreateInstance(clsid, None, 1, iid, ct.byref(factory)) != 0:
            return {}
        create = _method(factory, 3, ptr, out, ct.c_ulong)  # CreateClassEnumerator
        if create(factory, category, ct.byref(items), 0) != 0 or ole.CreateBindCtx(0, ct.byref(context)) != 0:
            return {}
        paths = {}
        next_item = _method(items, 3, ct.c_ulong, out, ptr)  # IEnumMoniker::Next
        item = ptr()
        while True:
            result = next_item(items, 1, ct.byref(item), None)
            if result != 0:
                # S_FALSE signals the end. A failing enumerator returned only a
                # prefix, which cannot establish a binding for the pair.
                return paths if result == 1 else {}
            name = ptr()
            try:
                display = _method(item, 20, ptr, ptr, out)  # IMoniker::GetDisplayName
                if display(item, context, None, ct.byref(name)) != 0 or not name:
                    return {}  # Partial enumeration cannot establish the order.
                paths[len(paths)] = device_key(ct.wstring_at(name))
            finally:
                if name:
                    ole.CoTaskMemFree(name)
                _release(item)
    finally:
        for obj in (context, items, factory):
            _release(obj)
        if hr >= 0:
            ole.CoUninitialize()
