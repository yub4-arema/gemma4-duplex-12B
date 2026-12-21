# v0.9.2 (v092_duplex_12b) ブラウザ音声会話 (http://localhost:8083/talk) をまとめて起動する。Ctrl+C で停止。
# speech.cpp TTS (:8081, GPU)、tofu-duplex v0.9.2 (:8083, GPU)、文字起こし ASR (:8085, CPU)。
# すでに起動済みの :8081 / :8085 は再利用し、終了時も止めない。
# ログと録音は v091\work\talk_logs\<日時> に保存する（v09/ には一切書き込まない）。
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
  [string]$Voice = "$env:USERPROFILE\dev\tofu\voice\tofu-v5.voice.gguf",
  [string]$Asr = "qwen3-asr-1.7b:q6_k",
  [int]$Port = 8083,
  [int]$TtsPort = 8081,
  [int]$AsrPort = 8085
)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $ProbeDir) { $ProbeDir = Join-Path $root "v091\work\probe_bundles\v092_duplex_12b" }
$python = Join-Path $root ".venv\Scripts\python.exe"
foreach ($path in $python, $Model, $Mmproj, $ProbeDir, $Speech) {
  if (-not (Test-Path $path)) { throw "見つかりません: $path" }
}

$logArgs = ""
if (-not $NoLog) {
  if (-not $LogDir) { $LogDir = Join-Path $root ("v091\work\talk_logs\" + (Get-Date -Format "yyyyMMdd_HHmmss")) }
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
    $startSpeech = Join-Path $Tofu "scripts\start-speech.ps1"
    if (Test-Path $startSpeech) {
      $tts = Start-Process powershell.exe -NoNewWindow -PassThru -ArgumentList `
        "-NoProfile -ExecutionPolicy Bypass -File `"$startSpeech`" -Exe `"$Speech`" -Voice `"$Voice`" -Port $TtsPort"
    } else {
      $env:GGML_VK_DISABLE_COOPMAT2 = "1"
      $tts = Start-Process $Speech -NoNewWindow -PassThru -ArgumentList `
        "serve irodori-tts-v5:q8_0 --device gpu --port $TtsPort --add-voice `"tofu=$Voice`" --voice tofu --steps 16"
    }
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

  $env:PYTHONPATH = Join-Path $root "v091\src"
  $duplex = Start-Process $python -NoNewWindow -PassThru -ArgumentList (
    "-m tofu_duplex.server --model `"$Model`" --mmproj `"$Mmproj`" --probe-dir `"$ProbeDir`" --no-require-patched" +
    " --backchannel-mode dynamic" +
    $(if ($NoTts) { " --no-tts" } else { " --tts-url http://127.0.0.1:$TtsPort" }) + " --port $Port" + $asrArgs + $logArgs)
  Wait-Up "http://127.0.0.1:$Port/health" $duplex "tofu-duplex v0.9.2"
  $health = Invoke-RestMethod "http://127.0.0.1:$Port/health"
  if (-not $health.ready) { throw "tofu-duplex v0.9.2 が ready になりません" }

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
