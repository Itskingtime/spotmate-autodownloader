@echo off
title OCR Screen Converter
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo The .venv folder is missing. Follow the install steps in README.md.
    pause
    exit /b 1
)

:menu
echo.
echo ==========================================
echo   OCR SCREEN CONVERTER
echo ==========================================
echo   S = START  (convert and download everything)
echo   T = Test   (finds buttons, clicks nothing)
echo   O = One item only
echo   Q = Quit
echo.
echo After choosing, you have 10 seconds to click your browser window.
echo Scroll the page to the top first.
echo EMERGENCY STOP: push the mouse into a screen corner.
echo.
choice /c STOQ /n /m "Press S, T, O or Q: "
if errorlevel 4 exit /b 0
if errorlevel 3 goto one
if errorlevel 2 goto test

".venv\Scripts\python.exe" ocr_converter.py --countdown 10
goto done

:test
".venv\Scripts\python.exe" ocr_converter.py --dry-run --countdown 10
if exist debug echo Check the newest dry_run picture in the debug folder.
goto done

:one
".venv\Scripts\python.exe" ocr_converter.py --max-items 1 --countdown 10

:done
echo.
echo Run finished or stopped. Read the messages above.
pause
goto menu
