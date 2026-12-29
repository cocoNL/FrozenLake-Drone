@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
if exist "..\.venv\Scripts\python.exe" goto project
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" goto activated
where py.exe >nul 2>nul
if not errorlevel 1 goto launcher
python -B -X utf8 recorder.py
goto finish
:project
"..\.venv\Scripts\python.exe" -B -X utf8 recorder.py
goto finish
:activated
"%VIRTUAL_ENV%\Scripts\python.exe" -B -X utf8 recorder.py
goto finish
:launcher
py -3 -B -X utf8 recorder.py
:finish
if not errorlevel 1 exit /b 0
echo.
echo 请检查 Python 3.10 以上版本、Tk 组件和 imageio-ffmpeg，详见 README.md。
pause
exit /b 1
