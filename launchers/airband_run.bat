@echo off
title B210 Airband Listener
set "CONDA_ROOT=%USERPROFILE%\anaconda3"
if not exist "%CONDA_ROOT%\Scripts\activate.bat" set "CONDA_ROOT=C:\ProgramData\anaconda3"
call "%CONDA_ROOT%\Scripts\activate.bat" "%CONDA_ROOT%"
call conda activate uhd
cd /d "%~dp0.."
python -c "import faster_whisper, sounddevice" 2>nul || (echo Installing speech-to-text and audio packages... & pip install faster-whisper sounddevice)
python airband.py
pause
