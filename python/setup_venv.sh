#!/usr/bin/env bash
#
# Build the redub Python virtual environments on Linux. CPU only.
#
# Linux counterpart of setup_venv.ps1. DirectML is Windows-only and the
# reference GPU (Radeon R9 270X, GCN 1.0) is not supported by ROCm, so every
# environment here runs on CPU:
#
#   * ONNX Runtime is the plain CPU build. onnxruntime, onnxruntime-directml and
#     onnxruntime-gpu all provide the same `onnxruntime` module and cannot
#     coexist, so the script still enforces exactly one of them.
#   * torch and torchaudio come from the PyTorch CPU wheel index. The default
#     PyPI Linux wheel bundles CUDA and pulls several GB of nvidia-* packages
#     that can never be used here.
#
# The repo lives on an NTFS drive shared with Windows, where python/.venv,
# .venv-whisper and .venv-embed are the Windows environments. Linux
# environments therefore default to the same names with a -linux suffix, which
# is where src/core/config.ts looks first on non-Windows platforms.
#
# Usage:
#   python/setup_venv.sh                 separation env   python/.venv-linux
#   python/setup_venv.sh --whisper       local ASR env    python/.venv-whisper-linux
#   python/setup_venv.sh --embed         embedding env    python/.venv-embed-linux
#   python/setup_venv.sh --venv /tmp/probe --force
#
# Options:
#   --venv PATH     where to create the environment
#   --python EXE    base interpreter (default: python3)
#   --whisper       build the optional local-ASR environment (requirements-whisper.txt)
#   --embed         build the speaker-embedding / gender / pyannote environment
#                   (requirements-embed.txt)
#   --force         delete an existing environment at the target path first

set -euo pipefail

# Verified on an i7-2600 (Sandy Bridge: AVX, no AVX2). Bump only after
# re-running this script on a CPU without AVX2; see the AVX2 note below.
TORCH_PIN="torch==2.14.0"
TORCHAUDIO_PIN="torchaudio==2.11.0"
TORCH_INDEX="https://download.pytorch.org/whl/cpu"
# In lockstep with the DirectML pin in setup_venv.ps1 and requirements.txt.
ONNX_CPU_PIN="onnxruntime==1.24.4"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

VENV_PATH=""
PYTHON="python3"
WHISPER=0
EMBED=0
FORCE=0

usage() {
    sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed -e '/^set -euo/d' -e 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --venv) VENV_PATH="${2:?--venv needs a path}"; shift 2 ;;
        --python) PYTHON="${2:?--python needs an interpreter}"; shift 2 ;;
        --whisper) WHISPER=1; shift ;;
        --embed) EMBED=1; shift ;;
        --force) FORCE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ $WHISPER -eq 1 && $EMBED -eq 1 ]]; then
    echo "--whisper and --embed build different environments; pick one." >&2
    exit 2
fi

if [[ $WHISPER -eq 1 ]]; then
    REQUIREMENTS="$SCRIPT_DIR/requirements-whisper.txt"
    : "${VENV_PATH:=$SCRIPT_DIR/.venv-whisper-linux}"
elif [[ $EMBED -eq 1 ]]; then
    REQUIREMENTS="$SCRIPT_DIR/requirements-embed.txt"
    : "${VENV_PATH:=$SCRIPT_DIR/.venv-embed-linux}"
else
    REQUIREMENTS="$SCRIPT_DIR/requirements.txt"
    : "${VENV_PATH:=$SCRIPT_DIR/.venv-linux}"
fi

if [[ -t 1 ]]; then
    C_STEP=$'\e[36m'; C_OK=$'\e[32m'; C_WARN=$'\e[33m'; C_ERR=$'\e[31m'; C_OFF=$'\e[0m'
else
    C_STEP=""; C_OK=""; C_WARN=""; C_ERR=""; C_OFF=""
fi
step() { printf '\n%s==> %s%s\n' "$C_STEP" "$1" "$C_OFF"; }
ok()   { printf '    %s%s%s\n' "$C_OK" "$1" "$C_OFF"; }
warn() { printf '    %s%s%s\n' "$C_WARN" "$1" "$C_OFF"; }
fail() {
    printf '\n%sFAILED: %s%s\n' "$C_ERR" "$1" "$C_OFF" >&2
    shift
    for line in "$@"; do printf '%s  %s%s\n' "$C_ERR" "$line" "$C_OFF" >&2; done
    exit 1
}

[[ -f "$REQUIREMENTS" ]] || fail "requirements file not found at $REQUIREMENTS"
command -v "$PYTHON" >/dev/null 2>&1 || fail "base interpreter '$PYTHON' not found" \
    "Install it (sudo apt install python3) or pass --python /path/to/python3."

# --- create the environment -------------------------------------------------

if [[ -e "$VENV_PATH" && $FORCE -eq 1 ]]; then
    step "Removing existing environment at $VENV_PATH"
    rm -rf "$VENV_PATH"
fi

VENV_PY="$VENV_PATH/bin/python"

if [[ -d "$VENV_PATH/Scripts" && ! -x "$VENV_PY" ]]; then
    fail "$VENV_PATH is a Windows environment (it has Scripts/, not bin/)." \
        "Leave it for Windows and use the default -linux path, or pass --venv elsewhere."
fi

if [[ -x "$VENV_PY" ]]; then
    step "Reusing existing environment at $VENV_PATH"
else
    step "Creating virtual environment at $VENV_PATH"
    if "$PYTHON" -c "import ensurepip" >/dev/null 2>&1; then
        "$PYTHON" -m venv "$VENV_PATH"
    else
        # Debian/Ubuntu ship ensurepip in a separate python3.X-venv package. Build
        # without pip and bootstrap it, rather than requiring sudo.
        pyver="$("$PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
        warn "ensurepip is missing (apt package python${pyver}-venv); bootstrapping pip with get-pip.py"
        "$PYTHON" -m venv --without-pip "$VENV_PATH"
        getpip="$(mktemp --suffix=.py)"
        trap 'rm -f "$getpip"' EXIT
        curl -fsSL https://bootstrap.pypa.io/get-pip.py -o "$getpip" \
            || fail "could not download get-pip.py" "Or install ensurepip: sudo apt install python${pyver}-venv"
        "$VENV_PY" "$getpip" --quiet
    fi
    [[ -x "$VENV_PY" ]] || fail "venv creation reported success but $VENV_PY is missing"
fi

version="$("$VENV_PY" -c "import sys; print('.'.join(map(str, sys.version_info[:3])))")"
ok "interpreter $version at $VENV_PY"

step "Upgrading pip"
"$VENV_PY" -m pip install --upgrade --quiet pip

# --- install requirements ---------------------------------------------------

# torch first, from the CPU index, so the requirements install below finds it
# already satisfied and never resolves the CUDA build from PyPI. demucs pulls
# torch into the separation env; the embedding env lists it directly. The
# whisper env needs no torch at all.
#
# AVX2: the x86_64 Linux wheels for torch and onnxruntime are compiled for a
# baseline ISA and pick AVX2/AVX-512 kernels at runtime, so they run on CPUs
# without AVX2, just slower. The pins above were verified on such a CPU.
if [[ $WHISPER -eq 0 ]]; then
    step "Installing CPU-only $TORCH_PIN and $TORCHAUDIO_PIN from $TORCH_INDEX"
    "$VENV_PY" -m pip install --quiet --index-url "$TORCH_INDEX" "$TORCH_PIN" "$TORCHAUDIO_PIN"
fi

if [[ $WHISPER -eq 0 && $EMBED -eq 0 ]]; then
    # Before the requirements file, so its `onnxruntime>=1.17` marker line is
    # already satisfied by the pinned build instead of resolving the newest one.
    step "Installing $ONNX_CPU_PIN"
    "$VENV_PY" -m pip install --quiet "$ONNX_CPU_PIN"
fi

# audio-separator requires `diffq` off Windows (diffq-fixed on Windows), and
# diffq has no cp312 Linux wheel, so pip compiles it and needs Python.h. Without
# root, unpack the matching libpython-dev headers into the venv instead.
if [[ $WHISPER -eq 0 && $EMBED -eq 0 ]]; then
    py_include="$("$VENV_PY" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
    if [[ ! -f "$py_include/Python.h" ]]; then
        pyver="$("$VENV_PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
        warn "Python.h is missing (apt package python${pyver}-dev); diffq compiles from source and needs it"
        command -v apt-get >/dev/null 2>&1 && command -v dpkg-deb >/dev/null 2>&1 \
            || fail "cannot build diffq without Python headers" "Install them: sudo apt install python${pyver}-dev"
        hdr="$VENV_PATH/.python-headers"
        debdir="$(mktemp -d)"
        (cd "$debdir" && apt-get download -q "libpython${pyver}-dev" >/dev/null) \
            || fail "apt-get download libpython${pyver}-dev failed" "Install the headers: sudo apt install python${pyver}-dev"
        rm -rf "$hdr"
        dpkg-deb -x "$debdir"/libpython"${pyver}"-dev_*.deb "$hdr"
        rm -rf "$debdir"
        triplet="$(gcc -dumpmachine 2>/dev/null || echo x86_64-linux-gnu)"
        [[ -f "$hdr/usr/include/$triplet/python${pyver}/pyconfig.h" ]] \
            || fail "unpacked headers lack $triplet/python${pyver}/pyconfig.h" "Install them: sudo apt install python${pyver}-dev"
        # Debian's pyconfig.h includes <$triplet/python3.X/pyconfig.h>, so the
        # include root is needed as well as the python3.X directory.
        export CPPFLAGS="-I$hdr/usr/include/python${pyver} -I$hdr/usr/include ${CPPFLAGS:-}"
        ok "using unpacked headers in $hdr (sudo apt install python${pyver}-dev makes this unnecessary)"
    fi
fi

step "Installing requirements from $(basename "$REQUIREMENTS") (this may take a while)"
"$VENV_PY" -m pip install --extra-index-url "$TORCH_INDEX" -r "$REQUIREMENTS"

# --- torch must be the CPU build ---------------------------------------------

if [[ $WHISPER -eq 0 ]]; then
    step "Checking that torch is the CPU-only build"
    nvidia="$("$VENV_PY" -m pip list --format=freeze | grep -i '^nvidia-' || true)"
    torch_cuda="$("$VENV_PY" -c 'import torch; print(torch.version.cuda or "")')"
    if [[ -n "$torch_cuda" || -n "$nvidia" ]]; then
        fail "a CUDA build of torch was installed (cuda=$torch_cuda)." \
            "Repair: $VENV_PY -m pip install --force-reinstall --index-url $TORCH_INDEX $TORCH_PIN $TORCHAUDIO_PIN" \
            "then: $VENV_PY -m pip uninstall -y \$($VENV_PY -m pip list --format=freeze | grep -i '^nvidia-' | cut -d= -f1)"
    fi
    ok "$("$VENV_PY" -c 'import torch; print("torch %s, cpu kernels %s" % (torch.__version__, torch.backends.cpu.get_cpu_capability()))')"
fi

# Shared CPU smoke test: exercises the conv, matmul, recurrent and FFT kernels
# that separation, ECAPA and pyannote use, so an illegal-instruction crash on a
# CPU without AVX2 shows up here rather than mid-run.
TORCH_SMOKE='
def torch_smoke(info):
    try:
        import torch
        torch.manual_seed(0)
        x = torch.randn(2, 80, 400)
        y = torch.nn.Conv1d(80, 128, 5)(x)
        z = torch.nn.LSTM(128, 64, batch_first=True)(y.transpose(1, 2))[0]
        s = torch.stft(torch.randn(16000), 512, window=torch.hann_window(512), return_complex=True)
        m = torch.randn(256, 256) @ torch.randn(256, 256)
        info["torch_smoke"] = bool(torch.isfinite(z).all() and torch.isfinite(m).all() and s.numel() > 0)
        info["torch_cpu_capability"] = torch.backends.cpu.get_cpu_capability()
    except Exception as err:
        info["ok"] = False
        info["torch_smoke"] = False
        info["errors"].append("torch CPU smoke test failed: %s" % err)
'

# --- whisper environment: verify and stop ------------------------------------

if [[ $WHISPER -eq 1 ]]; then
    step "Verifying the local ASR environment"
    result="$("$VENV_PY" - <<'PY'
import json
info = {"ok": True, "errors": []}
try:
    from faster_whisper import WhisperModel  # noqa: F401
    info["faster_whisper"] = True
except Exception as err:
    info["ok"] = False
    info["faster_whisper"] = False
    info["errors"].append("faster-whisper import failed: %s" % err)
try:
    import ctranslate2
    info["ctranslate2"] = ctranslate2.__version__
    info["ct2_cpu_types"] = sorted(ctranslate2.get_supported_compute_types("cpu"))
except Exception as err:
    info["ok"] = False
    info["ctranslate2"] = None
    info["errors"].append("ctranslate2 failed: %s" % err)
try:
    import onnxruntime as ort
    info["onnxruntime"] = ort.__version__
except Exception as err:
    info["onnxruntime"] = None
    info["errors"].append("onnxruntime import failed: %s" % err)
print(json.dumps(info))
PY
)"
    field() { printf '%s' "$result" | "$VENV_PY" -c "import json,sys; v=json.load(sys.stdin).get('$1'); print(', '.join(v) if isinstance(v, list) else v)"; }
    ok "faster-whisper   $(field faster_whisper)"
    ok "ctranslate2      $(field ctranslate2) (cpu types: $(field ct2_cpu_types))"
    ok "onnxruntime      $(field onnxruntime)"
    if [[ "$(field ok)" != "True" ]]; then
        mapfile -t errs < <(printf '%s' "$result" | "$VENV_PY" -c "import json,sys; print('\n'.join(json.load(sys.stdin)['errors']))")
        fail "local ASR environment verification errors:" "${errs[@]}"
    fi
    printf '\n%sLocal ASR environment ready at %s%s\n' "$C_OK" "$VENV_PATH" "$C_OFF"
    echo "Plain onnxruntime here is expected; it is isolated from the separation venv."
    echo "Next: redub doctor"
    exit 0
fi

# --- embedding environment: verify and stop ----------------------------------

if [[ $EMBED -eq 1 ]]; then
    step "Verifying the speaker-embedding environment"
    result="$(cd "$SCRIPT_DIR" && "$VENV_PY" - <<PY
import json
info = {"ok": True, "errors": []}
$TORCH_SMOKE
torch_smoke(info)
try:
    from speechbrain.inference.speaker import EncoderClassifier  # noqa: F401
    info["speechbrain"] = True
except Exception:
    try:
        from speechbrain.pretrained import EncoderClassifier  # noqa: F401
        info["speechbrain"] = True
    except Exception as err:
        info["ok"] = False
        info["speechbrain"] = False
        info["errors"].append("speechbrain import failed: %s" % err)
try:
    import sklearn  # noqa: F401
    info["sklearn"] = True
except Exception as err:
    info["ok"] = False
    info["sklearn"] = False
    info["errors"].append("scikit-learn import failed: %s" % err)
try:
    from pyannote.audio import Pipeline  # noqa: F401
    import pyannote.audio
    info["pyannote"] = pyannote.audio.__version__
except Exception as err:
    info["ok"] = False
    info["pyannote"] = None
    info["errors"].append("pyannote.audio import failed: %s" % err)
try:
    import sys
    sys.path.insert(0, ".")
    from ecapa_gender import ECAPA_gender  # noqa: F401
    info["gender_classifier"] = True
except Exception as err:
    info["ok"] = False
    info["gender_classifier"] = False
    info["errors"].append("ecapa_gender import failed: %s" % err)
print(json.dumps(info))
PY
)"
    field() { printf '%s' "$result" | "$VENV_PY" -c "import json,sys; v=json.load(sys.stdin).get('$1'); print(', '.join(v) if isinstance(v, list) else v)"; }
    ok "torch smoke      $(field torch_smoke) (cpu kernels $(field torch_cpu_capability))"
    ok "speechbrain      $(field speechbrain)"
    ok "sklearn          $(field sklearn)"
    ok "pyannote.audio   $(field pyannote)"
    ok "ecapa_gender     $(field gender_classifier)"
    if [[ "$(field ok)" != "True" ]]; then
        mapfile -t errs < <(printf '%s' "$result" | "$VENV_PY" -c "import json,sys; print('\n'.join(json.load(sys.stdin)['errors']))")
        fail "speaker-embedding environment verification errors:" "${errs[@]}"
    fi
    printf '\n%sSpeaker embedding environment ready at %s%s\n' "$C_OK" "$VENV_PATH" "$C_OFF"
    echo "pyannote pipelines are gated on Hugging Face: set HF_TOKEN before diarize-check / resegment."
    echo "Next: redub diarize-check <project>"
    exit 0
fi

# --- enforce a single ONNX Runtime -------------------------------------------

step "Enforcing a single ONNX Runtime package (CPU)"

# pip list, not an import check: two conflicting distributions can both be
# installed while only one module wins.
onnx_installed() {
    "$VENV_PY" -m pip list --format=freeze \
        | grep -iE '^onnxruntime(-directml|-gpu)?==' || true
}
conflicting="$(onnx_installed | grep -iE '^onnxruntime-(directml|gpu)==' | cut -d= -f1 || true)"
if [[ -n "$conflicting" ]]; then
    warn "found a conflicting ONNX Runtime; removing: $(echo $conflicting)"
    # shellcheck disable=SC2086
    "$VENV_PY" -m pip uninstall -y $conflicting
fi
# Force-reinstall: uninstalling a sibling build deletes shared files the plain
# package also owns, leaving it listed but broken.
ok "installing $ONNX_CPU_PIN"
"$VENV_PY" -m pip install --quiet --force-reinstall --no-deps "$ONNX_CPU_PIN"

# --- verify -------------------------------------------------------------------

step "Verifying the environment"

result="$("$VENV_PY" - <<PY
import json
info = {"ok": True, "errors": []}
$TORCH_SMOKE
torch_smoke(info)
try:
    import onnxruntime as ort
    info["onnxruntime"] = ort.__version__
    info["providers"] = list(ort.get_available_providers())
except Exception as err:
    info["ok"] = False
    info["errors"].append("onnxruntime import failed: %s" % err)
    info["providers"] = []
try:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper
    import onnxruntime as ort
    graph = helper.make_graph(
        [helper.make_node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1]),
         helper.make_node("Relu", ["c"], ["r"]),
         helper.make_node("Flatten", ["r"], ["f"]),
         helper.make_node("MatMul", ["f", "m"], ["y"])],
        "smoke",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 32, 32]),
         helper.make_tensor_value_info("w", TensorProto.FLOAT, [8, 4, 3, 3]),
         helper.make_tensor_value_info("m", TensorProto.FLOAT, [8 * 32 * 32, 16])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 16])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    out = sess.run(None, {
        "x": rng.standard_normal((1, 4, 32, 32), dtype=np.float32),
        "w": rng.standard_normal((8, 4, 3, 3), dtype=np.float32),
        "m": rng.standard_normal((8 * 32 * 32, 16), dtype=np.float32)})[0]
    info["onnx_smoke"] = bool(np.isfinite(out).all())
except ImportError:
    info["onnx_smoke"] = "skipped (onnx not installed)"
except Exception as err:
    info["ok"] = False
    info["onnx_smoke"] = False
    info["errors"].append("onnxruntime CPU smoke test failed: %s" % err)
try:
    from audio_separator.separator import Separator  # noqa: F401
    info["audio_separator"] = True
except Exception as err:
    info["ok"] = False
    info["errors"].append("audio-separator import failed: %s" % err)
    info["audio_separator"] = False
try:
    import demucs.separate  # noqa: F401
    info["demucs"] = True
except Exception as err:
    info["ok"] = False
    info["errors"].append("demucs import failed: %s" % err)
    info["demucs"] = False
try:
    import soundfile, numpy  # noqa: F401
    info["soundfile"] = True
except Exception as err:
    info["ok"] = False
    info["errors"].append("soundfile/numpy import failed: %s" % err)
print(json.dumps(info))
PY
)"

field() { printf '%s' "$result" | "$VENV_PY" -c "import json,sys; v=json.load(sys.stdin).get('$1'); print(', '.join(v) if isinstance(v, list) else v)"; }
ok "torch smoke      $(field torch_smoke) (cpu kernels $(field torch_cpu_capability))"
ok "onnxruntime      $(field onnxruntime)"
ok "providers        $(field providers)"
ok "onnx smoke       $(field onnx_smoke)"
ok "audio-separator  $(field audio_separator)"
ok "demucs           $(field demucs)"

# Re-check for duplicates after all installs, since pip may have pulled one back
# in as a dependency of something else.
mapfile -t onnx_packages < <(onnx_installed)
if [[ ${#onnx_packages[@]} -gt 1 ]]; then
    fail "multiple ONNX Runtime packages are installed:" "${onnx_packages[@]}" \
        "They provide the same module; remove all but one."
fi

if [[ "$(field ok)" != "True" ]]; then
    mapfile -t errs < <(printf '%s' "$result" | "$VENV_PY" -c "import json,sys; print('\n'.join(json.load(sys.stdin)['errors']))")
    fail "environment verification errors:" "${errs[@]}"
fi

if [[ "$(field providers)" != *CPUExecutionProvider* ]]; then
    fail "CPUExecutionProvider is not available." \
        "Repair: $VENV_PY -m pip install --force-reinstall --no-deps $ONNX_CPU_PIN"
fi

if ! grep -qw avx2 /proc/cpuinfo; then
    warn "CPU has no AVX2: separation measured 2.58x realtime on this class of machine."
fi

printf '\n%sEnvironment ready (CPU only).%s\n' "$C_OK" "$C_OFF"
echo "Next: redub doctor"
exit 0
