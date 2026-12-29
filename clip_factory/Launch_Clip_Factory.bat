@echo off
title Clip Factory Launcher
cd /d "c:\Users\dmcpc\Desktop\Clipping Project\clip_factory"

REM Check if Clip Factory is already running on port 8000
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/api/health' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }"
if %errorlevel%==0 (
    echo Clip Factory is already running! Opening browser...
    start "" "http://127.0.0.1:8000/campaigns"
    exit /b 0
)

echo Starting Clip Factory server...
start "Clip Factory Server" /D "c:\Users\dmcpc\Desktop\Clipping Project\clip_factory" cmd /k ".\.venv\Scripts\python.exe main.py"

echo Waiting for server to come online...
powershell -NoProfile -Command "for ($i=0; $i -lt 30; $i++) { try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/api/health' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { break } } catch {}; Start-Sleep -Milliseconds 700 }"

start "" "http://127.0.0.1:8000/campaigns"
exit /b 0
