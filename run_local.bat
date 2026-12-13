@echo off
setlocal
python -m pip install -r requirements.txt
python -m src.train
pause
