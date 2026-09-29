<#
.SYNOPSIS
  Build the redub Python virtual environment with working DirectML acceleration.

.DESCRIPTION
  Wraps venv creation and pip install so the ONNX Runtime situation cannot go
  wrong silently. onnxruntime, onnxruntime-directml and onnxruntime-gpu all
  provide the same `onnxruntime` module and cannot coexist; whichever was
  installed last wins, and if plain onnxruntime wins, separation quietly runs on
  CPU at roughly 6x the wall time instead of failing. That is the exact mistake
  this script exists to prevent, so it finishes by asserting that
  DmlExecutionProvider is actually available.

  Written for Windows PowerShell 5.1, so it avoids newer syntax and cmdlet
  parameters (no ternaries, no ConvertTo-Json -AsArray).

.PARAMETER VenvPath
  Where to create the environment. Defaults to python\.venv next to this script.

.PARAMETER Python
  The base interpreter used to create the venv. Defaults to `python` on PATH.

.PARAMETER SkipDirectML
  Install plain onnxruntime instead of the DirectML build. For machines without
  DirectX 12, or for CPU-only comparison runs.

.PARAMETER Whisper
  Build the optional local-ASR environment (python\.venv-whisper) from
  requirements-whisper.txt instead of the separation environment.

  These are deliberately separate environments. faster-whisper depends on plain
  onnxruntime, which conflicts with onnxruntime-directml, and a single
  environment containing both silently loses DirectML and runs separation about
  6x slower. Keeping them apart makes that impossible.

.PARAMETER Force
  Delete an existing environment at VenvPath first.

.EXAMPLE
  .\python\setup_venv.ps1

.EXAMPLE
  .\python\setup_venv.ps1 -Whisper

.EXAMPLE
  .\python\setup_venv.ps1 -VenvPath C:\temp\probe-venv -Force
#>

[CmdletBinding()]
param(
    [string] $VenvPath = "",
    [string] $Python = "python",
    [switch] $SkipDirectML,
    [switch] $Whisper,
    [switch] $Embed,
    [switch] $Force
)

$ErrorActionPreference = 'Stop'

# Pinned in lockstep with python/requirements.txt.
$DirectMLPin = "onnxruntime-directml==1.24.4"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

if ($Whisper) {
    $requirements = Join-Path $scriptDir "requirements-whisper.txt"
    if ($VenvPath -eq "") { $VenvPath = Join-Path $scriptDir ".venv-whisper" }
} elseif ($Embed) {
    $requirements = Join-Path $scriptDir "requirements-embed.txt"
    if ($VenvPath -eq "") { $VenvPath = Join-Path $scriptDir ".venv-embed" }
} else {
    $requirements = Join-Path $scriptDir "requirements.txt"
    if ($VenvPath -eq "") { $VenvPath = Join-Path $scriptDir ".venv" }
}

function Write-Step($message) {
    Write-Host ""
    Write-Host "==> $message" -ForegroundColor Cyan
}

function Write-Ok($message) {
    Write-Host "    $message" -ForegroundColor Green
}

function Write-Warn($message) {
    Write-Host "    $message" -ForegroundColor Yellow
}

function Invoke-Checked {
    <#
      Run a command and throw on a non-zero exit code.

      pip failures otherwise scroll past and leave a half-built environment that
      looks fine until a stage fails much later.
    #>
    param(
        [string] $Exe,
        [string[]] $Arguments,
        [string] $What
    )
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$What failed with exit code $LASTEXITCODE"
    }
}

if (-not (Test-Path $requirements)) {
    throw "requirements.txt not found at $requirements"
}

# --- create the environment -------------------------------------------------

if ((Test-Path $VenvPath) -and $Force) {
    Write-Step "Removing existing environment at $VenvPath"
    Remove-Item -Recurse -Force $VenvPath
}

$venvPython = Join-Path $VenvPath "Scripts\python.exe"

if (Test-Path $venvPython) {
    Write-Step "Reusing existing environment at $VenvPath"
} else {
    Write-Step "Creating virtual environment at $VenvPath"
    Invoke-Checked -Exe $Python -Arguments @("-m", "venv", $VenvPath) -What "venv creation"
    if (-not (Test-Path $venvPython)) {
        throw "venv creation reported success but $venvPython is missing"
    }
}

$version = & $venvPython -c "import sys; print('.'.join(map(str, sys.version_info[:3])))"
Write-Ok "interpreter $version at $venvPython"

Write-Step "Upgrading pip"
Invoke-Checked -Exe $venvPython -Arguments @("-m", "pip", "install", "--upgrade", "--quiet", "pip") -What "pip upgrade"

# --- install requirements ---------------------------------------------------

Write-Step "Installing requirements (this downloads torch and may take a while)"
Invoke-Checked -Exe $venvPython -Arguments @("-m", "pip", "install", "-r", $requirements) -What "requirements install"

# --- whisper environment: verify and stop ----------------------------------

if ($Whisper) {
    Write-Step "Verifying the local ASR environment"

    $whisperProbe = @'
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
    import onnxruntime as ort
    info["onnxruntime"] = ort.__version__
except Exception as err:
    info["onnxruntime"] = None
    info["errors"].append("onnxruntime import failed: %s" % err)
print(json.dumps(info))
'@
    $probeFile = Join-Path $env:TEMP ("redub-whisper-probe-" + [guid]::NewGuid().ToString() + ".py")
    Set-Content -Path $probeFile -Value $whisperProbe -Encoding UTF8
    try {
        $raw = & $venvPython $probeFile
    } finally {
        Remove-Item $probeFile -Force -ErrorAction SilentlyContinue
    }
    $result = $raw | ConvertFrom-Json

    Write-Ok ("faster-whisper   " + $result.faster_whisper)
    Write-Ok ("onnxruntime      " + $result.onnxruntime)

    if (-not $result.ok) {
        Write-Host ""
        Write-Host "FAILED: local ASR environment verification errors:" -ForegroundColor Red
        foreach ($e in $result.errors) { Write-Host "  $e" -ForegroundColor Red }
        exit 1
    }

    Write-Host ""
    Write-Host "Local ASR environment ready at $VenvPath" -ForegroundColor Green
    Write-Host "Plain onnxruntime here is expected; it is isolated from the separation venv."
    Write-Host "Next: redub doctor"
    exit 0
}

if ($Embed) {
    Write-Step "Verifying the speaker-embedding environment"

    $embedProbe = @'
import json
info = {"ok": True, "errors": []}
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
print(json.dumps(info))
'@
    $probeFile = Join-Path $env:TEMP ("redub-embed-probe-" + [guid]::NewGuid().ToString() + ".py")
    Set-Content -Path $probeFile -Value $embedProbe -Encoding UTF8
    try {
        $raw = & $venvPython $probeFile
    } finally {
        Remove-Item $probeFile -Force -ErrorAction SilentlyContinue
    }
    $result = $raw | ConvertFrom-Json

    Write-Ok ("speechbrain      " + $result.speechbrain)
    Write-Ok ("sklearn          " + $result.sklearn)

    if (-not $result.ok) {
        Write-Host ""
        Write-Host "FAILED: speaker-embedding environment verification errors:" -ForegroundColor Red
        foreach ($e in $result.errors) { Write-Host "  $e" -ForegroundColor Red }
        exit 1
    }

    Write-Host ""
    Write-Host "Speaker embedding environment ready at $VenvPath" -ForegroundColor Green
    Write-Host "Isolated from onnxruntime-directml. Next: redub diarize-check <project>"
    exit 0
}

# --- enforce a single ONNX Runtime -----------------------------------------

Write-Step "Enforcing a single ONNX Runtime package"

# `pip list` is the source of truth here rather than an import check, because two
# conflicting distributions can both be "installed" while only one module wins.
$installed = & $venvPython -m pip list --format=freeze
$hasPlain = $false
$hasDml = $false
$hasGpu = $false
foreach ($line in $installed) {
    $name = ($line -split "==")[0].ToLower()
    if ($name -eq "onnxruntime") { $hasPlain = $true }
    if ($name -eq "onnxruntime-directml") { $hasDml = $true }
    if ($name -eq "onnxruntime-gpu") { $hasGpu = $true }
}

if ($SkipDirectML) {
    Write-Warn "SkipDirectML set: leaving plain onnxruntime in place (CPU only)"
    if ($hasDml) {
        Invoke-Checked -Exe $venvPython -Arguments @("-m", "pip", "uninstall", "-y", "onnxruntime-directml") -What "onnxruntime-directml uninstall"
    }
    if (-not $hasPlain) {
        Invoke-Checked -Exe $venvPython -Arguments @("-m", "pip", "install", "--quiet", "onnxruntime") -What "onnxruntime install"
    }
} else {
    if ($hasPlain -or $hasGpu) {
        Write-Warn "found a conflicting ONNX Runtime; removing it"
        $toRemove = @("-m", "pip", "uninstall", "-y")
        if ($hasPlain) { $toRemove += "onnxruntime" }
        if ($hasGpu) { $toRemove += "onnxruntime-gpu" }
        Invoke-Checked -Exe $venvPython -Arguments $toRemove -What "conflicting onnxruntime uninstall"
    }

    # Always force-reinstall. Uninstalling onnxruntime deletes DLLs it shares
    # with onnxruntime-directml, so an existing DirectML install can be left
    # broken by the step above even though pip still lists it.
    Write-Ok "installing $DirectMLPin"
    Invoke-Checked -Exe $venvPython -Arguments @(
        "-m", "pip", "install", "--quiet", "--force-reinstall", "--no-deps", $DirectMLPin
    ) -What "onnxruntime-directml install"
}

# --- verify -----------------------------------------------------------------

Write-Step "Verifying the environment"

$probe = @'
import json, sys
info = {"ok": True, "errors": []}
try:
    import onnxruntime as ort
    info["onnxruntime"] = ort.__version__
    info["providers"] = list(ort.get_available_providers())
except Exception as err:
    info["ok"] = False
    info["errors"].append("onnxruntime import failed: %s" % err)
    info["providers"] = []
try:
    from audio_separator.separator import Separator  # noqa: F401
    info["audio_separator"] = True
except Exception as err:
    info["ok"] = False
    info["errors"].append("audio-separator import failed: %s" % err)
    info["audio_separator"] = False
try:
    import soundfile, numpy  # noqa: F401
    info["soundfile"] = True
except Exception as err:
    info["ok"] = False
    info["errors"].append("soundfile/numpy import failed: %s" % err)
print(json.dumps(info))
'@

$probeFile = Join-Path $env:TEMP ("redub-probe-" + [guid]::NewGuid().ToString() + ".py")
Set-Content -Path $probeFile -Value $probe -Encoding UTF8
try {
    $raw = & $venvPython $probeFile
} finally {
    Remove-Item $probeFile -Force -ErrorAction SilentlyContinue
}

$result = $raw | ConvertFrom-Json

Write-Ok ("onnxruntime      " + $result.onnxruntime)
Write-Ok ("providers        " + ($result.providers -join ", "))
Write-Ok ("audio-separator  " + $result.audio_separator)

# Re-check for duplicates after all installs, since pip may have pulled one back
# in as a dependency of something else.
$installed = & $venvPython -m pip list --format=freeze
$onnxPackages = @()
foreach ($line in $installed) {
    $name = ($line -split "==")[0].ToLower()
    if ($name -eq "onnxruntime" -or $name -eq "onnxruntime-directml" -or $name -eq "onnxruntime-gpu") {
        $onnxPackages += $line
    }
}
if ($onnxPackages.Count -gt 1) {
    Write-Host ""
    Write-Host "FAILED: multiple ONNX Runtime packages are installed:" -ForegroundColor Red
    foreach ($p in $onnxPackages) { Write-Host "  $p" -ForegroundColor Red }
    Write-Host "They provide the same module; remove all but one." -ForegroundColor Red
    exit 1
}

if (-not $result.ok) {
    Write-Host ""
    Write-Host "FAILED: environment verification errors:" -ForegroundColor Red
    foreach ($e in $result.errors) { Write-Host "  $e" -ForegroundColor Red }
    exit 1
}

$hasDmlProvider = $result.providers -contains "DmlExecutionProvider"
if (-not $SkipDirectML -and -not $hasDmlProvider) {
    Write-Host ""
    Write-Host "FAILED: DmlExecutionProvider is not available." -ForegroundColor Red
    Write-Host "Separation would fall back to CPU, roughly 6x slower on this class of machine." -ForegroundColor Red
    Write-Host "Repair with:" -ForegroundColor Red
    Write-Host "  $venvPython -m pip uninstall -y onnxruntime onnxruntime-gpu" -ForegroundColor Red
    Write-Host "  $venvPython -m pip install --force-reinstall --no-deps $DirectMLPin" -ForegroundColor Red
    exit 1
}

Write-Host ""
if ($hasDmlProvider) {
    Write-Host "Environment ready. DirectML acceleration is available." -ForegroundColor Green
} else {
    Write-Host "Environment ready (CPU only, as requested)." -ForegroundColor Green
}
Write-Host "Next: redub doctor"
exit 0
