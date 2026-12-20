@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto verify
echo Creating the RideSense environment...
py -3.12 -V >nul 2>&1
if not errorlevel 1 (
    py -3.12 -m venv .venv
    goto verify
)
python -c "import sys; assert sys.version_info[:2]==(3,12)" >nul 2>&1
if not errorlevel 1 (
    python -m venv .venv
    goto verify
)
set "BUNDLED=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if exist "%BUNDLED%" "%BUNDLED%" -m venv .venv
:verify
"%PY%" -c "import sys; assert sys.version_info[:2]==(3,12) and sys.maxsize>2**32" >nul 2>&1
if errorlevel 1 (
    echo RideSense needs 64-bit Python 3.12. Install it and rename any incompatible .venv folder.
    goto failed
)
"%PY%" -c "from importlib.metadata import version; from pathlib import Path; assert all(version(p)==v for p,v in (s.split('==') for s in Path('requirements.txt').read_text().splitlines() if s.strip()))" >nul 2>&1
if errorlevel 1 (
    echo Installing required packages. The TensorFlow download may take several minutes.
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
)
if "%~1"=="--check" (
    "%PY%" -m pip check
    exit /b
)
echo Starting RideSense AI. Open the local URL printed below. Press Ctrl+C to stop.
"%PY%" -m streamlit run app.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Could not start RideSense. See the error above and README.md.
pause
exit /b 1
