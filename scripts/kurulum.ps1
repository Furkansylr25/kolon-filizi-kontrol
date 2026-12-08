# Windows kurulum betigi: sanal ortami kurar, bagimliliklari yukler, testleri calistirir.
# Yonetici yetkisi gerekmez. Kullanim (proje klasorunde):
#   powershell -ExecutionPolicy Bypass -File scripts\kurulum.ps1
# Not: Windows PowerShell 5.1 BOM'suz UTF-8 dosyalarda Turkce karakterleri bozdugu icin
# bu betikteki mesajlar bilerek ASCII yazilmistir.

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Error "Python bulunamadi. Python 3.12 veya ustunu (64-bit) python.org'dan kurun."
}

$surum = python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ([version]$surum -lt [version]"3.12") {
    Write-Error "Python $surum bulundu; en az 3.12 gerekli."
}

if (-not (Test-Path ".venv")) {
    Write-Host "Sanal ortam olusturuluyor (.venv)..."
    python -m venv .venv
}
$py = ".\.venv\Scripts\python.exe"

& $py -m pip install --upgrade pip

if (Test-Path "requirements.txt") {
    Write-Host "Sabit surumler requirements.txt dosyasindan kuruluyor..."
    & $py -m pip install -r requirements.txt
} else {
    Write-Host "requirements.txt yok: requirements.in kuruluyor ve surumler sabitleniyor..."
    & $py -m pip install -r requirements.in
    $kilit = & $py -m pip freeze --exclude-editable
    [System.IO.File]::WriteAllLines((Join-Path (Get-Location) "requirements.txt"), $kilit)
    Write-Host "requirements.txt olusturuldu. Bu dosyayi depoya ekleyin."
}
if ($LASTEXITCODE -ne 0) { Write-Error "Paket kurulumu basarisiz." }

& $py -m pip install -e . --no-deps

Write-Host "`nTestler calistiriliyor..."
& $py -m pytest
if ($LASTEXITCODE -ne 0) { Write-Error "Testler basarisiz." }

Write-Host "`nOrnek parametre dosyasi dogrulaniyor..."
& $py -m filiz config-dogrula config\ornek_proje.yaml
if ($LASTEXITCODE -ne 0) { Write-Error "Ornek YAML dogrulanamadi." }

Write-Host "`nGuvenlik taramasi (pip-audit, internet gerekir)..."
& $py -m pip_audit -r requirements.txt

Write-Host "`nKurulum tamamlandi."
