@echo off
cd /d "%~dp0"
echo Iniciando Atelier IA. Espera a que aparezca "Modelos listos" y abre http://localhost:8000
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" web_app.py
) else (
    python web_app.py
)
pause
