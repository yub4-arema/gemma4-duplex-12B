# One-command launcher for Audio-IN -> Text-OUT Duplex v2 Test Cockpit
param(
  [int]$LlamaPort = 18082,
  [int]$DemoPort = 8765,
  [int]$IrodoriPort = 8081,
  [switch]$WithIrodori,
  [switch]$OpenBrowser
)
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path "$PSScriptRoot\..").Path
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) { throw "Virtualenv python not found: $PythonExe" }

function Test-PortHealth([string]$Url) {
  try {
    $r = Invoke-WebRequest -Uri $Url -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
    return ($r.StatusCode -ge 200 -and $r.StatusCode -lt 500)
  } catch {
    return $false
  }
}

if (-not (Test-PortHealth "http://127.0.0.1:$LlamaPort/health")) {
  Write-Host "[1/3] Starting llama-server (Duplex v0.4 GGUF + mmproj) on 127.0.0.1:$LlamaPort ..."
  $llamaScript = Join-Path $PSScriptRoot "start_duplex_llama.ps1"
  Start-Process powershell -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-File", $llamaScript, "-Port", "$LlamaPort")
  $deadline = (Get-Date).AddSeconds(90)
  while (-not (Test-PortHealth "http://127.0.0.1:$LlamaPort/health")) {
    if ((Get-Date) -gt $deadline) { throw "Timed out waiting for llama-server on :$LlamaPort" }
    Start-Sleep -Milliseconds 700
  }
  Write-Host "      llama-server is ready!"
} else {
  Write-Host "[1/3] llama-server already running on 127.0.0.1:$LlamaPort"
}

if ($WithIrodori -and -not (Test-PortHealth "http://127.0.0.1:$IrodoriPort/health")) {
  $irodoriScript = "C:\Users\tsuch\dev\tofu\Tofu\scripts\start-irodori.ps1"
  if (Test-Path $irodoriScript) {
    Write-Host "[2/3] Starting Irodori-TTS v5 on 127.0.0.1:$IrodoriPort ..."
    Start-Process powershell -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-File", $irodoriScript, "-Port", "$IrodoriPort")
  } else {
    Write-Warning "Irodori start script not found ($irodoriScript); Edge-TTS fallback works out of the box."
  }
} else {
  Write-Host "[2/3] Irodori-TTS check complete (port $IrodoriPort; Edge-TTS works built-in)"
}

$demoUrl = "http://127.0.0.1:$DemoPort"
Write-Host "[3/3] Starting Duplex v2 Web Cockpit at $demoUrl"
if ($OpenBrowser) { Start-Process $demoUrl }

Set-Location $RepoRoot
& $PythonExe -m tofu_llm.demo.server `
  --host 127.0.0.1 `
  --port $DemoPort `
  --llama-url "http://127.0.0.1:$LlamaPort" `
  --irodori-url "http://127.0.0.1:$IrodoriPort" `
  --project-root $RepoRoot
exit $LASTEXITCODE
