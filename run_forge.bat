@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\dance-forge.exe" (
    echo [r15-dance-forge] Virtual environment not found. Create it first:
    echo   py -3.11 -m venv .venv
    echo   .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
    pause
    exit /b 1
)

echo ============================================================
echo   r15-dance-forge -- Live Drop-Folder to Roblox Studio Sync
echo ============================================================
echo.
".venv\Scripts\dance-forge.exe" watch input --install-plugin
pause
