@echo off
rem Double-click to start the Telegram bot. Keep this window open while the bot runs.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo The virtual environment is missing. See "Setup" in README.md.
    pause
    exit /b 1
)
title Invoice Telegram bot
".venv\Scripts\python.exe" telegram_bot.py
echo.
echo The bot has stopped. Read any error above, then press a key to close this window.
pause
