@echo off
setlocal
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python src\evaluate_models.py --verify-live
