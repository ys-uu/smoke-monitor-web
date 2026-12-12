@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHON_EXE="
set "PROBE=import sys; sys.exit(not ((3,9) <= sys.version_info[:2] < (3,13) and sys.maxsize > 2**32))"
if not exist "utils\bootstrap.py" (
    echo 请解压完整项目后运行 start.bat，桌面快捷方式应指向项目内的文件。
    goto failed
)
call :find_python
if defined PYTHON_EXE goto run
echo 未找到可用的 64 位 Python 3.9 至 3.12。
if not "%~1"=="" goto help_python
where.exe winget.exe >nul 2>&1 || goto help_python
choice /C YN /M "是否通过 WinGet 为当前用户安装 Python 3.11 并继续启动"
if not "%errorlevel%"=="1" goto help_python
winget install --id Python.Python.3.11 --exact --source winget --scope user
if errorlevel 1 goto help_python
call :find_python
if defined PYTHON_EXE goto run

:help_python
echo 请安装 64 位 Python 3.11 后重试，或将 SMOKE_PYTHON 设为 python.exe 完整路径。
echo https://www.python.org/downloads/windows/
goto failed

:find_python
call :probe ".venv\Scripts\python.exe"
if defined PYTHON_EXE exit /b
if defined SMOKE_PYTHON call :probe "%SMOKE_PYTHON%"
if defined CONDA_PREFIX call :probe "%CONDA_PREFIX%\python.exe"
if defined PYTHON_EXE exit /b
for %%V in (311 310 312 39) do (
    call :probe "%LocalAppData%\Programs\Python\Python%%V\python.exe"
    call :probe "%ProgramFiles%\Python%%V\python.exe"
)
if defined PYTHON_EXE exit /b
where.exe py.exe >nul 2>&1 && (
    for %%V in (3.11 3.10 3.12 3.9) do (
        if not defined PYTHON_EXE for /f "delims=" %%P in ('py -%%V -c "import sys; print(sys.executable)" 2^>nul') do call :probe "%%P"
    )
)
if defined PYTHON_EXE exit /b
for /f "delims=" %%P in ('where.exe python.exe python3.exe 2^>nul') do (
    if /i not "%%~dpP"=="%LocalAppData%\Microsoft\WindowsApps\" call :probe "%%P"
)
if defined PYTHON_EXE exit /b
if exist "%UserProfile%\.conda\environments.txt" (
    for /f "usebackq delims=" %%E in ("%UserProfile%\.conda\environments.txt") do call :probe "%%E\python.exe"
)
if defined PYTHON_EXE exit /b
for %%D in ("%UserProfile%\miniconda3" "%UserProfile%\anaconda3" "%ProgramData%\miniconda3" "%ProgramData%\anaconda3") do (
    call :probe "%%~D\python.exe"
    for /d %%E in ("%%~D\envs\*") do call :probe "%%E\python.exe"
)
exit /b

:probe
if defined PYTHON_EXE exit /b
if not exist "%~1" exit /b
"%~1" -c "%PROBE%" >nul 2>&1
if not errorlevel 1 set "PYTHON_EXE=%~f1"
exit /b

:run
"%PYTHON_EXE%" "utils\bootstrap.py" %*
if errorlevel 1 goto failed
popd
exit /b 0

:failed
echo 启动失败，请检查上面的报错。
popd
if "%~1"=="" pause
exit /b 1
