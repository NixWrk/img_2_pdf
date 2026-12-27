@echo off
setlocal EnableExtensions DisableDelayedExpansion

rem Use this checkout for both the app and its Python workers. Keep relative
rem CLI paths anchored to the caller, but keep that directory off sys.path.
set "PYTHONPATH=%~dp0src"
set "PYTHONSAFEPATH=1"
if not exist "%PYTHONPATH%\uniscan\__init__.py" (
  echo [UniScan] Missing source package in "%PYTHONPATH%". 1>&2
  exit /b 1
)

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "NEEDS_INSTALL=0"

if not exist "%VENV_PY%" (
  echo [UniScan] Creating virtual environment... 1>&2
  where py >nul 2>nul
  if errorlevel 1 (
    python -m venv "%~dp0.venv"
  ) else (
    py -3.11 -m venv "%~dp0.venv"
    if errorlevel 1 py -3 -m venv "%~dp0.venv"
  )
  if errorlevel 1 python -m venv "%~dp0.venv"
  if errorlevel 1 goto :error
  "%VENV_PY%" -c "import sys; raise SystemExit(sys.version_info < (3, 11))"
  if errorlevel 1 (
    echo [UniScan] Python 3.11 or newer is required. 1>&2
    goto :error
  )
  set "NEEDS_INSTALL=1"
)

if "%NEEDS_INSTALL%"=="0" (
  "%VENV_PY%" -c "import cv2, PySide6.QtWidgets, img2pdf, numpy, onnxruntime, PIL, pypdfium2" >nul 2>nul
  if errorlevel 1 set "NEEDS_INSTALL=1"
)

if "%NEEDS_INSTALL%"=="1" (
  echo [UniScan] Installing dependencies... 1>&2
  "%VENV_PY%" -m pip install -e "%~dp0." 1>&2
  if errorlevel 1 goto :error
)

echo [UniScan] Launching from "%PYTHONPATH%"... 1>&2
"%VENV_PY%" -m uniscan %*
set "APP_EXIT=%ERRORLEVEL%"

if not "%APP_EXIT%"=="0" (
  echo [UniScan] Application exited with code %APP_EXIT%. 1>&2
)

exit /b %APP_EXIT%

:error
echo [UniScan] Startup failed. 1>&2
exit /b 1
