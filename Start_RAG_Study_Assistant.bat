@echo off
setlocal
cd /d "%~dp0"

rem Prefer this project’s virtual environment when available.
set "RAG_PYTHON="
if exist "%~dp0.venv\Scripts\python.exe" set "RAG_PYTHON=%~dp0.venv\Scripts\python.exe"

rem Fall back to the Python environment previously used for this project.
if not defined RAG_PYTHON if exist "%~dp0..\Personalized_AI_Study_Assisstant\.venv\Scripts\python.exe" set "RAG_PYTHON=%~dp0..\Personalized_AI_Study_Assisstant\.venv\Scripts\python.exe"

rem Last resort: use Python available on PATH.
if not defined RAG_PYTHON set "RAG_PYTHON=python"

echo Starting the RAG Study Assistant...
echo The browser should open at http://localhost:8501
echo Keep this window open while using the app. Press Ctrl+C here to stop it.
echo.

"%RAG_PYTHON%" -m streamlit run app.py --server.address 127.0.0.1 --server.headless false

if errorlevel 1 (
    echo.
    echo The app could not start. Check that Streamlit and the project requirements are installed.
    echo Install them from this folder with: python -m pip install -r requirements.txt
    pause
)

endlocal
