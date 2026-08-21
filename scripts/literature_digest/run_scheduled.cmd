@echo off
setlocal
cd /d "%~dp0\..\.."
python -B -m scripts.literature_digest.run_daily --config configs\arxiv_digest_ai4materials.json
exit /b %errorlevel%
