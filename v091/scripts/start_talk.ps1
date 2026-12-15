# ブラウザで話せる簡易音声会話 (http://localhost:8083/talk) をまとめて起動する。Ctrl+C で止める。
# speech.cpp の TTS (:8081, GPU)、tofu-duplex (:8083, GPU)、相手の発話を画面に出す文字起こし (:8085, CPU)。
# すでに動いている :8081 / :8085 はそのまま使い、終了時も止めない。
# 会話のログと録音は v091\work\talk_logs\<日時> に残る (-LogDir で変更、-NoLog で無効)。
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
if (-not $ProbeDir) { $ProbeDir = Join-Path $root "v09\work\probe_bundles\option_c_v4" }
$python = Join-Path $root ".venv\Scripts\python.exe"
foreach ($path in $python, $Model, $Mmproj, $ProbeDir, $Speech) {
  if (-not (Test-Path $path)) { throw "見つかりません: $path" }
}

$logArgs = ""
if (-not $NoLog) {
  if (-not $LogDir) { $LogDir = Join-Path $root ("v091\work\talk_logs\" + (Get-Date -Format "yyyyMMdd_HHmmss")) }
  # Why trim: 引用符の直前の \ は引用符を打ち消す。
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

# Why taskkill /T: venv の python.exe と powershell 経由の speech.exe は子プロセスが本体。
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
    # Why not wait: 文字起こしは画面の表示だけで、会話は待たせない。
    $asrArgs = " --asr-url $asrUrl"
  }

  $env:PYTHONPATH = Join-Path $root "v091\src"
  $duplex = Start-Process $python -NoNewWindow -PassThru -ArgumentList (
    "-m tofu_duplex.server --model `"$Model`" --mmproj `"$Mmproj`" --probe-dir `"$ProbeDir`"" +
    $(if ($NoTts) { " --no-tts" } else { " --tts-url http://127.0.0.1:$TtsPort" }) + " --port $Port" + $asrArgs + $logArgs)
  Wait-Up "http://127.0.0.1:$Port/health" $duplex "tofu-duplex"
  if (-not (Invoke-RestMethod "http://127.0.0.1:$Port/health").ready) { throw "tofu-duplex が ready になりません" }

  Write-Host "http://localhost:$Port/talk"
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
