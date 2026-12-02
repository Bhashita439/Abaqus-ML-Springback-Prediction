@echo off
cd /d "%~dp0"
echo Starting Abaqus-ML Springback Prediction Dashboard...
echo Your browser will open automatically at http://localhost:8501
python -m streamlit run scripts/app.py
pause
