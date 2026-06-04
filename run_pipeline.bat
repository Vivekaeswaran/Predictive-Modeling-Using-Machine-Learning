@echo off
cd /d "C:\Users\vivek\OneDrive\Desktop\Task2"

echo ============================================
echo  ML Predictive Modeling Pipeline
echo ============================================
echo.

REM ── Only regenerate if dataset is missing ──
if not exist "data\dataset.csv" (
    echo [1/4] Generating dataset...
    python generate_data.py
) else (
    echo [1/4] Dataset already exists, skipping.
)
echo.

REM ── Only retrain if models are missing ──
if not exist "output\models\random_forest.pkl" (
    echo [2/4] Training models...
    python train_models.py
) else (
    echo [2/4] Models already trained, skipping.
)
echo.

echo [3/4] Generating charts (8 types)...
python evaluate_models.py
echo.

echo [4/4] Building dashboard...
python build_dashboard.py
echo.

echo ============================================
echo  DONE! Open index.html in your browser.
echo ============================================
pause
