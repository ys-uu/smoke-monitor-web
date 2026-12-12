@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1

where py >nul 2>nul
if %errorlevel%==0 (
    py -3 "%~dp0utils\bootstrap.py" %*
) else (
    python "%~dp0utils\bootstrap.py" %*
 )

if errorlevel 1 (
    echo.
    echo 启动失败，请把上面的报错发给我。
    pause
)
