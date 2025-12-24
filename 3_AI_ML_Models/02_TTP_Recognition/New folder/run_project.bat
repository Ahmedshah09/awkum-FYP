@echo off
echo ==================================================
echo   🚀 STARTING AEGIS DEFENSE SYSTEM...
echo ==================================================
echo.

:: 1. Force install/update necessary libraries
echo [*] Checking libraries (this fixes the 'Module Not Found' error)...
pip install streamlit plotly pandas numpy scikit-learn joblib

:: 2. Run the dashboard using the Python Module method (Fixes 'Streamlit not recognized')
echo.
echo [*] Launching Dashboard...
python -m streamlit run dashboard.py

:: 3. Pause if it crashes so you can see the error
if %errorlevel% neq 0 (
    echo.
    echo ❌ CRITICAL ERROR: The dashboard crashed.
    echo Please take a screenshot of this window.
    pause
)