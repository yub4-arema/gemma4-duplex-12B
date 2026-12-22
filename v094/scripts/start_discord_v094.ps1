# v0.9.4 (v094_duplex_12b) を Discord 通話経由でテストするワンコマンド起動スクリプト。Ctrl+C で全停止。
#   相手の声: Tofu の audio-capture.exe (--process-name Discord, 16kHz WASAPI プロセスループバック + AGC)
#   トウフの声: Irodori-TTS v5 MF (4-step, 無音トリム) -> CABLE Input (VB-Audio Virtual Cable) -> Discord マイク (CABLE Output)
# すでに起動済みの TTS (:8081) / ASR (:8085) は再利用し、終了時も止めない。
# probe bundle は v094\work\probe_bundles\v094_duplex_12b を優先し、無ければ v093 の bundle を読み取り専用で使う。
param(
  [ValidateSet("discord", "mic")]
  [string]$Source = "discord",
  [string]$ProcessName = "Discord",
  [string]$MicName = "",
  [string]$OutputDevice = "CABLE Input",
  [string]$MonitorDevice = "",
  [double]$Speed = 1.0,
  [double]$InputGainDb = 0.0,
  [switch]$NoAgc,
  [switch]$NoAsr,
  [switch]$NoLog,
  [string]$LogDir = "",
  [string]$SystemFile = "",
  [string]$Model = "$env:USERPROFILE\models\gemma-4-12b-it-qat-q4_0.gguf",
  [string]$Mmproj = "$env:USERPROFILE\models\mmproj-gemma-4-12B-it-BF16.gguf",
  [string]$ProbeDir = "",
  [string]$CaptureExe = "$env:USERPROFILE\dev\tofu\Tofu\apps\aituber\tools\audio-capture\bin\audio-capture.exe",
  [string]$Speech = "$env:LOCALAPPDATA\Programs\speech.cpp\current\speech.exe",
  [string]$TtsModel = "irodori-tts-v5-mf:q8_0",
  [string]$Voice = "$env:USERPROFILE\dev\tofu\voice\tofu-v5-mf.voice.gguf",
  [int]$TtsSteps = 4,
  [int]$TtsFirstClauseSteps = 4,
  [string]$TtsBackend = "irodori",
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
$bridgeScript = Join-Path $PSScriptRoot "discord_duplex_bridge.py"
foreach ($path in $python, $Model, $Mmproj, $ProbeDir, $Speech, $CaptureExe, $bridgeScript) {
  if (-not (Test-Path $path)) { throw "見つかりません: $path" }
}

$logArgs = ""
if (-not $NoLog) {
  if (-not $LogDir) { $LogDir = Join-Path $root ("v094\work\discord_logs\" + (Get-Date -Format "yyyyMMdd_HHmmss")) }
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
  if (Test-Up "http://127.0.0.1:$TtsPort/health") {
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
  $agcServerArg = if ($NoAgc) { " --no-input-agc" } else { " --input-agc" }
  $env:PYTHONPATH = Join-Path $root "v094\src"
  Write-Host "tofu-duplex v0.9.4 (:$Port) を起動します..."
  $duplex = Start-Process $python -NoNewWindow -PassThru -ArgumentList (
    "-m tofu_duplex.server --model `"$Model`" --mmproj `"$Mmproj`" --probe-dir `"$ProbeDir`" --no-require-patched" +
    " --backchannel-mode dynamic --tts-backend $TtsBackend --tts-url http://127.0.0.1:$TtsPort" +
    " --tts-steps $TtsSteps --tts-first-clause-steps $TtsFirstClauseSteps --tts-default-speed $Speed" +
    " --port $Port" + $agcServerArg + $asrArgs + $logArgs)
  Wait-Up "http://127.0.0.1:$Port/health" $duplex "tofu-duplex v0.9.4"
  $health = Invoke-RestMethod "http://127.0.0.1:$Port/health"
  if (-not $health.ready) { throw "tofu-duplex v0.9.4 が ready になりません" }

  Write-Host "tofu-duplex $($health.version) ($($health.probe_bundle)) ready -> Discord 接続開始"
  Write-Host "  入力: $Source ($ProcessName) / 出力: $OutputDevice / AGC: $(-not $NoAgc)"
  if (-not $NoLog) { Write-Host "  ログ保存先: $LogDir" }

  $bridgeArgs = @(
    $bridgeScript,
    "--server-url", "http://127.0.0.1:$Port",
    "--source", $Source,
    "--process-name", $ProcessName,
    "--capture-exe", $CaptureExe,
    "--output-device", $OutputDevice,
    "--speed", "$Speed",
    "--steps", "$TtsSteps",
    "--input-gain-db", "$InputGainDb"
  )
  if ($NoAgc) { $bridgeArgs += @("--no-agc") }
  if ($MicName) { $bridgeArgs += @("--mic-name", $MicName) }
  if ($MonitorDevice) { $bridgeArgs += @("--monitor-device", $MonitorDevice) }
  if ($SystemFile) { $bridgeArgs += @("--system-file", $SystemFile) }

  & $python @bridgeArgs
} finally {
  Stop-Tree $duplex
  Stop-Tree $asrProcess
  Stop-Tree $tts
  $env:PYTHONPATH = $prevPythonPath
  $env:GGML_VK_DISABLE_COOPMAT2 = $prevCoopMat2
}
