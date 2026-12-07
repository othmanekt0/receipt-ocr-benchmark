param([ValidateSet('cpu','cuda')][string]$Device='cpu')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Création de .venv impossible.' }
}
$index = if ($Device -eq 'cuda') { 'https://download.pytorch.org/whl/cu126' } else { 'https://download.pytorch.org/whl/cpu' }
& .venv/Scripts/python -m pip install torch==2.7.1 --index-url $index
if ($LASTEXITCODE -ne 0) { throw 'Installation PyTorch impossible.' }
& .venv/Scripts/python -m pip install -r requirements-trocr.txt
if ($LASTEXITCODE -ne 0) { throw 'Installation des dépendances impossible.' }
& .venv/Scripts/python doctor.py
