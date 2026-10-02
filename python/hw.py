#!/usr/bin/env python3
"""
Hardware and runtime detection shared by separate.py, bench_separate.py and
`redub doctor`.

Exists because separation performance on this project is dominated by two facts
that are worth surfacing explicitly rather than discovering through a slow run:

  * Whether the CPU has AVX2. Without it (Sandy Bridge and older) transformer
    separation models run roughly an order of magnitude slower.
  * Whether ONNX Runtime can reach the GPU through DirectML, and how much VRAM
    that GPU has, which sets the audio chunk size.

Run directly for a JSON dump:
  python hw.py --json
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import subprocess
import sys

# Physical-core thread count is a better default than logical cores for these
# workloads; hyperthread siblings contend for the same vector units.
DEFAULT_THREAD_FALLBACK = 4


def cpu_flags() -> set[str]:
    """Best-effort CPU feature flags."""
    try:
        if sys.platform == "win32":
            return _windows_cpu_flags()
        with open("/proc/cpuinfo", encoding="utf8") as fh:
            for line in fh:
                if line.startswith(("flags", "Features")):
                    return set(line.split(":", 1)[1].split())
    except Exception:
        pass
    return set()


def _windows_cpu_flags() -> set[str]:
    """
    Probe AVX/AVX2 on Windows via IsProcessorFeaturePresent.

    Windows has no /proc/cpuinfo, and inferring from the CPU model string is
    guesswork. These two feature constants are documented and exact.
    """
    PF_XSAVE_ENABLED = 17         # implies AVX-capable OS support
    PF_AVX2_INSTRUCTIONS = 40
    PF_AVX512F_INSTRUCTIONS = 41
    PF_SSE4_2_INSTRUCTIONS = 38

    flags: set[str] = set()
    try:
        fn = ctypes.windll.kernel32.IsProcessorFeaturePresent
        fn.argtypes = [ctypes.c_uint32]
        fn.restype = ctypes.c_bool
        if fn(PF_SSE4_2_INSTRUCTIONS):
            flags.add("sse4_2")
        if fn(PF_XSAVE_ENABLED):
            flags.add("avx")
        if fn(PF_AVX2_INSTRUCTIONS):
            flags.update({"avx2", "fma"})
        if fn(PF_AVX512F_INSTRUCTIONS):
            flags.add("avx512f")
    except Exception:
        pass
    return flags


def cpu_model() -> str:
    """
    Marketing name of the CPU.

    platform.processor() is the model string on Windows but only the
    architecture ("x86_64") on Linux, so read /proc/cpuinfo there.
    """
    if sys.platform != "win32":
        try:
            with open("/proc/cpuinfo", encoding="utf8") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def physical_cores() -> int:
    """Physical core count, falling back to half the logical count."""
    try:
        if sys.platform == "win32":
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor | "
                 "Measure-Object -Property NumberOfCores -Sum).Sum"],
                capture_output=True, text=True, timeout=30,
            ).stdout.strip()
            if out.isdigit() and int(out) > 0:
                return int(out)
        else:
            import re
            with open("/proc/cpuinfo", encoding="utf8") as fh:
                text = fh.read()
            cores = re.findall(r"^cpu cores\s*:\s*(\d+)", text, re.M)
            if cores:
                sockets = len(set(re.findall(r"^physical id\s*:\s*(\d+)", text, re.M))) or 1
                return int(cores[0]) * sockets
    except Exception:
        pass
    logical = os.cpu_count() or DEFAULT_THREAD_FALLBACK
    return max(1, logical // 2)


SATURATED_ADAPTER_RAM = 0xFFF00000


def gpus() -> list[dict]:
    """
    Detected GPUs with VRAM in bytes, best source first.

    DXGI is preferred because it reports DedicatedVideoMemory exactly and
    enumerates the same adapters DirectML chooses from. The alternatives are both
    unreliable here: Win32_VideoController.AdapterRAM is a 32-bit field that
    saturates at 0xFFF00000, and the driver registry keys accumulate stale
    entries from every GPU the machine has ever had (this one has 13, most of
    them for cards no longer installed).
    """
    if sys.platform != "win32":
        return _linux_gpus()
    return _dxgi_gpus() or _windows_registry_gpus()


def _dxgi_gpus() -> list[dict]:
    """Enumerate adapters through DXGI via ctypes COM."""
    try:
        from ctypes import wintypes

        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

        class DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", wintypes.WCHAR * 128),
                ("VendorId", ctypes.c_uint),
                ("DeviceId", ctypes.c_uint),
                ("SubSysId", ctypes.c_uint),
                ("Revision", ctypes.c_uint),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", LUID),
                ("Flags", ctypes.c_uint),
            ]

        class GUID(ctypes.Structure):
            _fields_ = [("Data1", ctypes.c_uint), ("Data2", ctypes.c_ushort),
                        ("Data3", ctypes.c_ushort), ("Data4", ctypes.c_ubyte * 8)]

        # IID_IDXGIFactory1 {770aae78-f26f-4dba-a829-253c83d1b387}
        iid = GUID(0x770AAE78, 0xF26F, 0x4DBA,
                   (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))

        dxgi = ctypes.windll.dxgi
        factory = ctypes.c_void_p()
        if dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
            return []

        # Hand-rolled vtable dispatch. Slot numbers come from the COM interface
        # layout: IDXGIFactory1::EnumAdapters1 is 12, IDXGIAdapter1::GetDesc1 is
        # 10, and IUnknown::Release is 2.
        def vcall(obj, slot, restype, argtypes, *args):
            vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
            fn = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtable[slot])
            return fn(obj, *args)

        results: list[dict] = []
        try:
            index = 0
            while True:
                adapter = ctypes.c_void_p()
                hr = vcall(factory, 12, ctypes.HRESULT,
                           (ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)),
                           index, ctypes.byref(adapter))
                if hr != 0 or not adapter:
                    break
                try:
                    desc = DXGI_ADAPTER_DESC1()
                    if vcall(adapter, 10, ctypes.HRESULT,
                             (ctypes.POINTER(DXGI_ADAPTER_DESC1),),
                             ctypes.byref(desc)) == 0:
                        # Flags bit 1 is DXGI_ADAPTER_FLAG_SOFTWARE (the Basic
                        # Render Driver); it is not a real GPU.
                        is_software = bool(desc.Flags & 0x2)
                        vram = int(desc.DedicatedVideoMemory)
                        if not is_software and vram > 0:
                            results.append({
                                "name": desc.Description,
                                "vram_bytes": vram,
                                "shared_bytes": int(desc.SharedSystemMemory),
                                "driver": "",
                                "vram_trustworthy": True,
                                "source": "dxgi",
                            })
                finally:
                    vcall(adapter, 2, ctypes.c_ulong, ())
                index += 1
        finally:
            vcall(factory, 2, ctypes.c_ulong, ())
        return results
    except Exception:
        return []


def _windows_registry_gpus() -> list[dict]:
    """
    Fallback: match present video controllers to their driver registry key.

    Only controllers WMI reports as present are considered, since the registry
    retains keys for previously installed cards.
    """
    script = r"""
$ErrorActionPreference = 'SilentlyContinue'
$base = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
$keys = Get-ChildItem $base | ForEach-Object { Get-ItemProperty $_.PSPath }
$out = foreach ($c in Get-CimInstance Win32_VideoController) {
  $vram = 0
  foreach ($p in $keys) {
    if ($p.'DriverDesc' -eq $c.Name -and $p.'HardwareInformation.qwMemorySize') {
      $v = [uint64]$p.'HardwareInformation.qwMemorySize'
      if ($v -gt $vram) { $vram = $v }
    }
  }
  if ($vram -eq 0 -and $c.AdapterRAM -gt 0) { $vram = [uint64]$c.AdapterRAM }
  [pscustomobject]@{ name = $c.Name; vram = [string]$vram; driver = $c.DriverVersion }
}
# -AsArray does not exist in Windows PowerShell 5.1, so force an array by hand.
ConvertTo-Json -Compress -InputObject @($out)
"""
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True, text=True, timeout=60,
        )
        data = json.loads(proc.stdout.strip() or "[]")
        if isinstance(data, dict):
            data = [data]
        result = []
        for item in data:
            try:
                vram = int(item.get("vram") or 0)
            except (TypeError, ValueError):
                vram = 0
            result.append({
                "name": item.get("name") or "unknown",
                "vram_bytes": vram,
                "shared_bytes": 0,
                "driver": item.get("driver") or "",
                "vram_trustworthy": vram not in (0, SATURATED_ADAPTER_RAM),
                "source": "registry",
            })
        return result
    except Exception:
        return []


def _linux_gpus() -> list[dict]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30,
        )
        if out.returncode == 0:
            result = []
            for line in out.stdout.strip().splitlines():
                name, _, mem = line.partition(",")
                result.append({
                    "name": name.strip(),
                    "vram_bytes": int(float(mem.strip()) * 1024 * 1024),
                    "shared_bytes": 0,
                    "driver": "nvidia",
                    "vram_trustworthy": True,
                    "source": "nvidia-smi",
                })
            return result
    except Exception:
        pass
    return _drm_gpus()


def _drm_gpus() -> list[dict]:
    """
    AMD and Intel GPUs from the kernel DRM sysfs tree.

    Listed so doctor shows the card, not because anything here can use it: on
    Linux there is no DirectML, and GCN 1.0 cards such as the R9 270X are not
    supported by ROCm, so ONNX Runtime and torch stay on CPU. `accel` in
    summary() is driven by the available execution providers, never by this list.
    """
    import glob
    import re

    result = []
    for card in sorted(glob.glob("/sys/class/drm/card[0-9]*")):
        if not re.fullmatch(r"card\d+", os.path.basename(card)):
            continue  # connectors such as card1-HDMI-A-1
        dev = os.path.join(card, "device")

        def read(name: str) -> str:
            try:
                with open(os.path.join(dev, name), encoding="utf8") as fh:
                    return fh.read().strip()
            except OSError:
                return ""

        vendor = read("vendor").lower()
        if vendor not in ("0x1002", "0x8086"):
            continue
        driver = os.path.basename(os.path.realpath(os.path.join(dev, "driver")))
        vram_text = read("mem_info_vram_total")  # amdgpu only
        vram = int(vram_text) if vram_text.isdigit() else 0
        slot = os.path.basename(os.path.realpath(dev))
        name = ""
        try:
            proc = subprocess.run(["lspci", "-s", slot], capture_output=True,
                                  text=True, timeout=10)
            line = proc.stdout.strip()
            # "03:00.0 VGA compatible controller: Advanced Micro Devices ... [Radeon ...]"
            name = line.split(": ", 1)[1] if ": " in line else ""
        except Exception:
            pass
        if not name:
            name = f"{'AMD' if vendor == '0x1002' else 'Intel'} GPU {vendor}:{read('device')}"
        result.append({
            "name": name,
            "vram_bytes": vram,
            "shared_bytes": 0,
            "driver": driver,
            "vram_trustworthy": vram > 0,
            "source": "drm",
        })
    return result


def onnx_info() -> dict:
    try:
        import onnxruntime as ort
    except ImportError:
        return {"installed": False, "version": None, "providers": [],
                "directml": False, "cuda": False}
    providers = list(ort.get_available_providers())
    return {
        "installed": True,
        "version": ort.__version__,
        "providers": providers,
        "directml": "DmlExecutionProvider" in providers,
        "cuda": "CUDAExecutionProvider" in providers,
    }


def torch_info() -> dict:
    try:
        import torch
    except ImportError:
        return {"installed": False, "version": None, "cuda": False, "cpu_capability": None}
    capability = None
    getter = getattr(getattr(torch.backends, "cpu", None), "get_cpu_capability", None)
    if getter:
        try:
            capability = getter()
        except Exception:
            capability = None
    return {
        "installed": True,
        "version": torch.__version__,
        "cuda": bool(torch.cuda.is_available()),
        "cpu_capability": capability,
    }


def summary() -> dict:
    flags = cpu_flags()
    gpu_list = gpus()
    onnx = onnx_info()
    return {
        "platform": sys.platform,
        "cpu_model": cpu_model(),
        "logical_cores": os.cpu_count(),
        "physical_cores": physical_cores(),
        "avx": "avx" in flags,
        "avx2": "avx2" in flags,
        "avx512f": "avx512f" in flags,
        "cpu_flags": sorted(flags),
        "gpus": gpu_list,
        "onnx": onnx,
        "torch": torch_info(),
        "recommended_threads": physical_cores(),
        "accel": ("directml" if onnx.get("directml")
                  else "cuda" if onnx.get("cuda") else "cpu"),
    }


def apply_thread_limits(threads: int) -> None:
    """
    Pin thread-pool sizes. Must run before torch / onnxruntime import, because
    both read these on first use and cache the result.
    """
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = str(threads)


def vram_chunk_seconds(vram_bytes: int, *, floor: int = 60, ceiling: int = 600) -> int:
    """
    Audio chunk length for GPU separation, derived from VRAM.

    MDX-Net inference memory scales with the spectrogram held on device. Measured
    against a 2 GB card, roughly 120 s of 44.1 kHz stereo audio per GB leaves
    comfortable headroom for the model weights plus the driver's own reserve.
    Clamped so a tiny or unreported VRAM figure cannot produce absurd chunking.
    """
    if vram_bytes <= 0:
        return floor * 2
    gb = vram_bytes / (1024 ** 3)
    # Reserve ~0.7 GB for weights, driver, and desktop composition.
    usable = max(0.5, gb - 0.7)
    return int(max(floor, min(ceiling, usable * 120)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    info = summary()
    if args.json:
        print(json.dumps(info))
        return 0

    print(f"cpu               {info['cpu_model']}")
    print(f"cores             {info['physical_cores']} physical / {info['logical_cores']} logical")
    print(f"avx / avx2        {info['avx']} / {info['avx2']}")
    if not info["avx2"]:
        if info["accel"] == "cpu":
            print("                  no AVX2 and no GPU execution provider: CPU separation will be slow")
        else:
            print("                  no AVX2: CPU separation will be slow, prefer GPU")
    t = info["torch"]
    print(f"torch             {t['version'] or 'not installed'} "
          f"(cpu path {t['cpu_capability'] or 'n/a'}, cuda {t['cuda']})")
    o = info["onnx"]
    print(f"onnxruntime       {o['version'] or 'not installed'}")
    print(f"providers         {', '.join(o['providers']) or 'none'}")
    for gpu in info["gpus"]:
        vram = gpu["vram_bytes"] / (1024 ** 3)
        note = "" if gpu["vram_trustworthy"] else "  (driver-reported value looks unreliable)"
        print(f"gpu               {gpu['name']}  {vram:.1f} GB VRAM{note}")
        if info["accel"] == "cpu":
            print("                  no execution provider can use it here; running on CPU")
        else:
            print(f"                  chunk size {vram_chunk_seconds(gpu['vram_bytes'])} s")
    print(f"acceleration      {info['accel']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
