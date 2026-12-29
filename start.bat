@echo off
chcp 65001 >nul
cd /d "%~dp0"
set HF_HOME=D:\AI_Models\huggingface

rem --- pick an interpreter that has the deps installed ---
set "PY="
for %%P in (
  "%LOCALAPPDATA%\Programs\Python\Python314\python.exe"
  "C:\Python314\python.exe"
  "python"
) do (
  if not defined PY (
    %%~P -c "import streamlit, torch" >nul 2>&1 && set "PY=%%~P"
  )
)
if not defined PY (
  echo [ERROR] No Python with streamlit/torch found. Run: pip install -r requirements.txt
  pause & exit /b 1
)

echo Starting AI Interior Designer 4.0 (RTX 2080 + Gemini Vision)...
echo Using: %PY%
"%PY%" -m streamlit run app.py
pause