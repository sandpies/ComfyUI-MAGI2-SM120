"""What Windows says about this process's memory on the NVIDIA card (DXGI). Over the budget, Windows moves card memory to
normal RAM: nothing fails, but every step gets several times slower. CUDA itself does not report this."""
import ctypes
import uuid
from ctypes import wintypes


class _Info(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in ("budget", "usage", "available", "reserved")]


class _Desc(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar * 128), ("vendor", wintypes.UINT), ("device", wintypes.UINT), ("subsys", wintypes.UINT),
                ("revision", wintypes.UINT), ("dedicated", ctypes.c_size_t), ("system", ctypes.c_size_t), ("shared", ctypes.c_size_t),
                ("luid", ctypes.c_int64)]


def _call(obj, index, *args, types=()):
    table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *types)(table[index])(obj, *args)


def _guid(text):
    return (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID(text).bytes_le)


def _find():
    """The largest NVIDIA adapter as IDXGIAdapter3, or None."""
    factory, best, size, i = ctypes.c_void_p(), None, 0, 0
    if ctypes.windll.dxgi.CreateDXGIFactory1(_guid("770aae78-f26f-4dba-a829-253c83d1b387"), ctypes.byref(factory)):
        return None
    while True:
        adapter, desc, third = ctypes.c_void_p(), _Desc(), ctypes.c_void_p()
        if _call(factory, 7, i, ctypes.byref(adapter), types=(wintypes.UINT, ctypes.c_void_p)):  # EnumAdapters
            return best
        i += 1
        _call(adapter, 8, ctypes.byref(desc), types=(ctypes.c_void_p,))  # GetDesc
        if desc.vendor == 0x10DE and desc.dedicated > size and not _call(
                adapter, 0, _guid("645967a4-1392-4310-a798-8053ce3e93fd"), ctypes.byref(third), types=(ctypes.c_void_p, ctypes.c_void_p)):
            best, size = third, desc.dedicated


_adapter, _looked = None, False


def read():
    """{budget, on_card, in_ram} in bytes, or None where Windows does not tell. in_ram also counts the read buffers: a high
    number there is normal."""
    global _adapter, _looked
    try:
        if not _looked:
            _looked, _adapter = True, _find()
        if _adapter is None:
            return None
        got = []
        for segment in (0, 1):  # on the card, in normal RAM
            info = _Info()
            if _call(_adapter, 14, 0, segment, ctypes.byref(info), types=(wintypes.UINT, wintypes.UINT, ctypes.c_void_p)):
                return None
            got.append(info)
        return {"budget": got[0].budget, "on_card": got[0].usage, "in_ram": got[1].usage}
    except (OSError, AttributeError, ValueError):
        return None
