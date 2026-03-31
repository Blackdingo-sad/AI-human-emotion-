@echo off
if exist .venv (
    call .venv\Scripts\activate
) else (
    python -m venv .venv
    call .venv\Scripts\activate
)

if exist requirements.txt (
    echo requirements.txt found
    py -m pip install --upgrade pip
    py -m pip install -r requirements.txt
) else (
    echo requirements.txt not found
)
uvicorn backend.main:app --port 8000
