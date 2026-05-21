@echo off
setlocal enabledelayedexpansion

REM Enter current script directory
cd /d "%~dp0"

REM Find the first cpp file
set CPP_FILE=

for %%f in (*.cpp) do (
    set CPP_FILE=%%f
    goto found
)

:found

if "%CPP_FILE%"=="" (
    echo No .cpp file found.
    pause
    exit /b 1
)

REM Generate executable name
set EXE_FILE=%CPP_FILE:.cpp=.exe%

echo.
echo Compiling %CPP_FILE% with PThread support...
echo.

g++ -g -O2 -march=native -std=c++17 -pthread "%CPP_FILE%" -o "%EXE_FILE%"

if errorlevel 1 (
    echo.
    echo Build failed.
    pause
    exit /b 1
)

echo.
echo Build succeeded.
echo Output: %EXE_FILE%
echo.

pause