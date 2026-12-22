# v0.9.4 (v094_duplex_12b) ブラウザ音声会話 (http://localhost:8083/talk) をまとめて起動する。Ctrl+C で停止。
# speech.cpp TTS (:8081, GPU)、tofu-duplex v0.9.4 (:8083, GPU)、文字起こし ASR (:8085, CPU)。
# すでに起動済みの :8081 / :8085 は再利用し、終了時も止めない。
# ログと録音は v094\work\talk_logs\<日時> に保存する（v09/・v091/・v092/・v093/ には一切書き込まない）。
# probe bundle は v094\work\probe_bundles\v094_duplex_12b を優先し、無ければ v093 の bundle を読み取り専用で使う。
param(
  [switch]$NoBrowser,
  [switch]$NoAsr,
  [switch]$NoTts,
  [switch]$NoLog,
  [string]$LogDir = "",
  [string]$Model = "$env:USERPROFILE\models\gemma-4-12b-it-qat-q4_0.gguf",
  [string]$Mmproj = "$env:USERPROFILE\models\mmproj-gemma-4-12B-it-BF16.gguf",
  [string]$ProbeDir = "",
  [string]$Tofu = "$env:USERPROFILE\dev\tofu\Tofu",
  [string]$Speech = "$env:LOCALAPPDATA\Programs\speech.cpp\current\speech.exe",
  [string]$TtsModel = "irodori-tts-v5-mf:q8_0",
  [string]$Voice = "$env:USERPROFILE\dev\tofu\voice\tofu-v5-mf.voice.gguf",
  [int]$TtsSteps = 4,
  [string]$Asr = "qwen3-asr-1.7b:q6_k",
  [int]$Port = 8083,
  [int]$TtsPort = 8081,
  [int]$AsrPort = 8085
)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$probeNote = ""
if (-not $ProbeDir) {
  $probeV094 = Join-Path $root "v094\work\probe_bundles\v094_duplex_12b"
  $probeV093 = Join-Path $root "v093\work\probe_bundles\v093_duplex_12b"
  if (Test-Path $probeV094) {
    $ProbeDir = $probeV094
    $probeNote = "v094 probe bundle"
  } elseif (Test-Path $probeV093) {
    # v0.9.4 用 bundle がまだ無い間の読み取り専用フォールバック。v093 側には一切書き込まない。
    $ProbeDir = $probeV093
    $probeNote = "v093 probe bundle (read-only fallback)"
  } else {
    $ProbeDir = $probeV094
  }
} else {
  $probeNote = "custom probe dir"
}
$python = Join-Path $root ".venv\Scripts\python.exe"
foreach ($path in $python, $Model, $Mmproj, $ProbeDir, $Speech) {
  if (-not (Test-Path $path)) { throw "見つかりません: $path" }
}

$logArgs = ""
if (-not $NoLog) {
  if (-not $LogDir) { $LogDir = Join-Path $root ("v094\work\talk_logs\" + (Get-Date -Format "yyyyMMdd_HHmmss")) }
  $LogDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($LogDir).TrimEnd('\')
  $logArgs = " --log-dir `"$LogDir`""
}

function Test-Up([string]$Url) {
  try {
    Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 5 | Out-Null
    return $true
  } catch { return $false }
}

function Wait-Up([string]$Url, $Process, [string]$Name) {
  $end = (Get-Date).AddSeconds(300)
  while ((Get-Date) -lt $end) {
    if ($Process.HasExited) { throw "$Name が起動できずに終了しました" }
    if (Test-Up $Url) { return }
    Start-Sleep -Milliseconds 500
  }
  throw "$Name が 300 秒で起動しませんでした"
}

function Stop-Tree($Process) {
  if ($Process -and -not $Process.HasExited) {
    & taskkill.exe /PID $Process.Id /T /F | Out-Null
    $Process.WaitForExit(30000) | Out-Null
  }
}

if (Test-Up "http://127.0.0.1:$Port/health") { throw "ポート $Port はすでに使われています" }

$tts = $null
$asrProcess = $null
$duplex = $null
$prevPythonPath = $env:PYTHONPATH
$prevCoopMat2 = $env:GGML_VK_DISABLE_COOPMAT2
try {
  if ($NoTts) {
    Write-Host "TTS を起動しません (音声出力 OFF: テキスト返答のみ)"
  } elseif (Test-Up "http://127.0.0.1:$TtsPort/health") {
    Write-Host "起動済みの TTS (:$TtsPort) を使います"
  } else {
    $env:GGML_VK_DISABLE_COOPMAT2 = "1"
    Write-Host "TTS ($TtsModel, steps=$TtsSteps, voice=$(Split-Path $Voice -Leaf)) を起動します..."
    $tts = Start-Process $Speech -NoNewWindow -PassThru -ArgumentList `
      "serve $TtsModel --device gpu --port $TtsPort --add-voice `"tofu=$Voice`" --voice tofu --steps $TtsSteps"
    Wait-Up "http://127.0.0.1:$TtsPort/health" $tts "speech.exe"
  }

  $asrArgs = ""
  if (-not $NoAsr) {
    $asrUrl = "http://127.0.0.1:$AsrPort"
    if (-not (Test-Up "$asrUrl/health")) {
      $asrProcess = Start-Process $Speech -NoNewWindow -PassThru -ArgumentList "serve $Asr --device cpu --port $AsrPort"
    }
    $asrArgs = " --asr-url $asrUrl"
  }

  if ($probeNote) { Write-Host "probe: $probeNote ($ProbeDir)" }
  $env:PYTHONPATH = Join-Path $root "v094\src"
  $duplex = Start-Process $python -NoNewWindow -PassThru -ArgumentList (
    "-m tofu_duplex.server --model `"$Model`" --mmproj `"$Mmproj`" --probe-dir `"$ProbeDir`" --no-require-patched" +
    " --backchannel-mode dynamic" +
    $(if ($NoTts) { " --no-tts" } else { " --tts-url http://127.0.0.1:$TtsPort" }) + " --port $Port" + $asrArgs + $logArgs)
  Wait-Up "http://127.0.0.1:$Port/health" $duplex "tofu-duplex v0.9.4"
  $health = Invoke-RestMethod "http://127.0.0.1:$Port/health"
  if (-not $health.ready) { throw "tofu-duplex v0.9.4 が ready になりません" }

  Write-Host "tofu-duplex $($health.version) ($($health.probe_bundle)) ready: http://localhost:$Port/talk"
  if (-not $NoLog) { Write-Host "ログ保存先: $LogDir" }
  $talkUrl = "http://localhost:$Port/talk" + $(if ($NoTts) { "?mute=1" } else { "" })
  if (-not $NoBrowser) { Start-Process $talkUrl }
  while (-not $duplex.HasExited) { Start-Sleep -Seconds 1 }
} finally {
  Stop-Tree $duplex
  Stop-Tree $asrProcess
  Stop-Tree $tts
  $env:PYTHONPATH = $prevPythonPath
  $env:GGML_VK_DISABLE_COOPMAT2 = $prevCoopMat2
}
