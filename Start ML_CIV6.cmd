@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0"
if errorlevel 1 exit /b 1

set "ML_CIV6_PYTHON=%CD%\.venv\Scripts\python.exe"
if not exist "%ML_CIV6_PYTHON%" goto missing_python
if /i "%~1"=="--check" goto check_once
if /i "%~1"=="--help" goto help
if not "%~1"=="" goto help

:menu
echo.
echo ML_CIV6
echo =======
echo 1. Quick training check
echo 2. Train and save a new model ^(1,000 episodes^)
echo 3. Play the game
echo 4. Open PowerShell with Python ready
echo 0. Exit
echo.
choice /c 12340 /n /m "Choose 1-4 or 0: "
if errorlevel 5 goto finish
if errorlevel 4 goto open_terminal
if errorlevel 3 goto play
if errorlevel 2 goto train
if errorlevel 1 goto check
goto finish

:check
call :quick_check
goto after_run

:train
call :new_run training
if errorlevel 1 goto after_run
echo.
echo Saving the model and metrics to %ML_CIV6_RUN%
"%ML_CIV6_PYTHON%" run_game.py --episodes 1000 --max-steps 80 --eval-episodes 50 --checkpoint-every 50 --fresh --model-path "%ML_CIV6_RUN%\model.json" --metrics-dir "%ML_CIV6_RUN%"
goto after_run

:play
"%ML_CIV6_PYTHON%" game.py
goto after_run

:open_terminal
powershell.exe -NoLogo -NoProfile -NoExit -ExecutionPolicy Bypass -Command "& '.\.venv\Scripts\Activate.ps1'; Write-Host ''; Write-Host 'ML_CIV6 Python environment is ready.'; Write-Host 'Enter commands at the PS prompt. Example: python run_game.py --help'; Write-Host 'Type exit to return to the menu.'"
goto menu

:after_run
if errorlevel 1 echo The command did not finish successfully. See the message above.
echo.
pause
goto menu

:quick_check
call :new_run check
if errorlevel 1 exit /b 1
echo.
echo Running a short check. Evaluation timeouts are normal with a four-turn limit.
"%ML_CIV6_PYTHON%" run_game.py --episodes 2 --max-steps 4 --eval-episodes 2 --fresh --no-save --metrics-dir "%ML_CIV6_RUN%"
exit /b %errorlevel%

:new_run
set "ML_CIV6_RUN=runs\%~1-%RANDOM%-%RANDOM%"
if exist "%ML_CIV6_RUN%" goto new_run
mkdir "%ML_CIV6_RUN%"
exit /b %errorlevel%

:check_once
call :quick_check
set "ML_CIV6_RESULT=%errorlevel%"
popd
exit /b %ML_CIV6_RESULT%

:help
echo Double-click this file to choose training, play, or a Python-ready terminal.
echo Use --check to run the quick check without the menu.
goto finish

:missing_python
echo The project Python environment is missing.
echo Follow the Setup instructions in README.md, then reopen this launcher.
if "%~1"=="" pause
popd
exit /b 1

:finish
popd
exit /b 0
