@echo off
setlocal
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python src\generate_dataset.py --journeys 1000 --seed 42
