@echo off
chcp 65001 >nul
setlocal
title 滑坡 DIC 图像机位统一与对齐工具
cd /d "%~dp0"
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0align_ui.py"
) else (
    python "%~dp0align_ui.py"
)
if errorlevel 1 (
    echo.
    echo 启动失败，请检查 .venv 或 Python 及 PySide6/OpenCV 环境。
    pause
)
