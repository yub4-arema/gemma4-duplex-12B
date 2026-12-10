$ModelPath = "C:\Users\tsuch\models\duplex-gemma4-12b-v0.6-Q5_K_M-L0_12_Q8.gguf"
$RepoDir = "C:\Users\tsuch\dev\tofu\tofu-llm"
$LogFile = "$RepoDir\outputs\lv1_interview\v06_full_interview_run.log"
$SpeechExe = "$env:LOCALAPPDATA\Programs\speech.cpp\current\speech.exe"
$VoiceGguf = "C:\Users\tsuch\dev\tofu\voice\tofu-a-sidon.voice.gguf"

"[$(Get-Date -Format 'HH:mm:ss')] Starting speech.exe on port 18090..." | Out-File -FilePath $LogFile -Encoding utf8
$env:GGML_VK_DISABLE_COOPMAT2 = "1"
$speechProc = Start-Process -FilePath $SpeechExe -ArgumentList @(
    "serve", "irodori-tts:q8_0",
    "--device", "gpu",
    "--port", "18090",
    "--add-voice", "tofu=$VoiceGguf",
    "--voice", "tofu",
    "--steps", "16"
) -PassThru -WindowStyle Hidden

Start-Sleep -Seconds 7
"[$(Get-Date -Format 'HH:mm:ss')] Launching full-length 1.0x general-person interview (562.8s) with v0.6 Q5_K_M-L0_12_Q8..." | Add-Content -Path $LogFile
try {
    Push-Location $RepoDir
    $pyProc = Start-Process -FilePath "$RepoDir\.venv\Scripts\python.exe" -ArgumentList @(
        "-u", "scripts\run_realtime_duplex_bench.py",
        "--mode", "interview",
        "--start-s", "0",
        "--duration-s", "0",
        "--persona", "general",
        "--tag", "v06",
        "--model", $ModelPath
    ) -NoNewWindow -PassThru -Wait `
      -RedirectStandardOutput "$RepoDir\outputs\lv1_interview\v06_full_interview_stdout.log" `
      -RedirectStandardError "$RepoDir\outputs\lv1_interview\v06_full_interview_stderr.log"
    "[$(Get-Date -Format 'HH:mm:ss')] Python exited with code $($pyProc.ExitCode)" | Add-Content -Path $LogFile
} finally {
    Pop-Location
    if ($speechProc -and -not $speechProc.HasExited) {
        Stop-Process -Id $speechProc.Id -Force -ErrorAction SilentlyContinue
    }
    "[$(Get-Date -Format 'HH:mm:ss')] Stopped speech.exe and freed GPU VRAM." | Add-Content -Path $LogFile
}
