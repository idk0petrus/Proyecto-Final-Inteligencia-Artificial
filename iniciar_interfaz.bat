@echo off
cd /d "%~dp0"
echo Iniciando Atelier IA en http://localhost:8000
start "Atelier IA" http://localhost:8000
python -m http.server 8000 --directory interfaz
pause
