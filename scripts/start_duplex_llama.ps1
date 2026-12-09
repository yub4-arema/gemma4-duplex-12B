# Start local llama-server.exe with merged & F16-token-preserving Duplex v0.5 (ep3) GGUF + base mmproj
param(
  [string]$Exe = "$env:LOCALAPPDATA\Programs\llama.cpp\current\llama-server.exe",
  [string]$Model = "C:\Users\tsuch\models\duplex-gemma4-12b-v0.5-Q4_K_M.gguf",
  [string]$Mmproj = "C:\Users\tsuch\models\mmproj-gemma-4-12B-it-BF16.gguf",
  [string]$HostAddr = "127.0.0.1",
  [int]$Port = 18082,
  [int]$CtxSize = 8192
)
$ErrorActionPreference = "Stop"
if (-not (Test-Path $Exe)) { throw "llama-server.exe not found: $Exe" }
if (-not (Test-Path $Model)) { throw "Model GGUF not found: $Model" }
if (-not (Test-Path $Mmproj)) { throw "Mmproj GGUF not found: $Mmproj" }

& $Exe `
  --host $HostAddr `
  --port $Port `
  -m $Model `
  --mmproj $Mmproj `
  -ngl 99 `
  -fa on `
  -c $CtxSize `
  -np 1 `
  -ctk q8_0 `
  -ctv q8_0
exit $LASTEXITCODE
