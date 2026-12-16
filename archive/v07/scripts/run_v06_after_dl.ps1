$ErrorActionPreference = "Stop"
$ModelPath = "C:\Users\tsuch\models\duplex-gemma4-12b-v0.6-Q5_K_M-L0_12_Q8.gguf"
$RepoDir = "C:\Users\tsuch\dev\tofu\tofu-llm"
$LogFile = "$RepoDir\outputs\lv1_interview\v06_full_interview_run.log"
$SpeechExe = "$env:LOCALAPPDATA\Programs\speech.cpp\current\speech.exe"
$VoiceGguf = "C:\Users\tsuch\dev\tofu\voice\tofu-a-sidon.voice.gguf"

New-Item -ItemType Directory -Force -Path (Split-Path $LogFile) | Out-Null
"[$(Get-Date -Format 'HH:mm:ss')] Waiting for curl download of $ModelPath..." | Out-File -FilePath $LogFile -Encoding utf8

while ($true) {
    $curl = Get-Process curl -ErrorAction SilentlyContinue
    if ($null -eq $curl) { break }
    Start-Sleep -Seconds 15
}

$f = Get-Item $ModelPath -ErrorAction SilentlyContinue
if ($null -eq $f -or $f.Length -lt 10000000000) {
    $sz = if ($f) { $f.Length } else { 0 }
    "[$(Get-Date -Format 'HH:mm:ss')] ERROR: Model file missing or incomplete (size=$sz bytes). Aborting." | Add-Content -Path $LogFile
    exit 1
}

"[$(Get-Date -Format 'HH:mm:ss')] Download verified ($([math]::Round($f.Length / 1GB, 2)) GB). Starting speech.exe on port 18090..." | Add-Content -Path $LogFile
$env:GGML_VK_DISABLE_COOPMAT2 = "1"
$speechProc = Start-Process -FilePath $SpeechExe -ArgumentList @(
    "serve", "irodori-tts:q8_0",
    "--device", "gpu",
    "--port", "18090",
    "--add-voice", "tofu=$VoiceGguf",
    "--voice", "tofu",
    "--steps", "16"
) -PassThru -WindowStyle Hidden

Start-Sleep -Seconds 8
"[$(Get-Date -Format 'HH:mm:ss')] Running full-length 1.0x general-person interview (562.8s)..." | Add-Content -Path $LogFile
try {
    Push-Location $RepoDir
    & "$RepoDir\.venv\Scripts\python.exe" -u "scripts\run_realtime_duplex_bench.py" `
        --mode interview `
        --start-s 0 `
        --duration-s 0 `
        --persona general `
        --tag v06 `
        --model $ModelPath 2>> "$RepoDir\outputs\lv1_interview\v06_full_interview_stderr.log" | Tee-Object -FilePath $LogFile -Append
    "[$(Get-Date -Format 'HH:mm:ss')] FULL_INTERVIEW_V06_DONE" | Add-Content -Path $LogFile
} finally {
    Pop-Location
    if ($speechProc -and -not $speechProc.HasExited) {
        Stop-Process -Id $speechProc.Id -Force -ErrorAction SilentlyContinue
    }
    "[$(Get-Date -Format 'HH:mm:ss')] Stopped speech.exe and freed GPU VRAM." | Add-Content -Path $LogFile
}
