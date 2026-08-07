@echo off
echo Starting Chatterbox Web UI...
call .\venv_cuda\Scripts\activate.bat
python web_ui.py
pause
