@echo off
chcp 65001 >nul
setlocal
set "PYW_EXE=%LocalAppData%\Programs\Python\Python314\pythonw.exe"
if not exist "%PYW_EXE%" (
  for /f "delims=" %%I in ('where pythonw 2^>nul') do (
    set "PYW_EXE=%%I"
    goto :launch
  )
)
if not exist "%PYW_EXE%" set "PYW_EXE=python"
:launch
start "" "%PYW_EXE%" "%~dp0run_desktop.py" %*
