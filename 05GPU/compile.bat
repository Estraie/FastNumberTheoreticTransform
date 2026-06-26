@echo off
setlocal

cd /d "%~dp0"

for %%f in (*.cu) do (
    set "CU_FILE=%%f"
    goto found
)

echo No .cu file found.
pause
exit /b

:found

set "EXE_FILE=%CU_FILE:.cu=.exe%"

echo.
echo Compiling %CU_FILE%...
echo.

nvcc -O2 -std=c++17 -lineinfo -Xcompiler="/O2,/GL,/arch:AVX2" "%CU_FILE%" -o "%EXE_FILE%"

if errorlevel 1 (
    echo.
    echo Build failed.
    pause
    exit /b 1
)

echo.
echo Build succeeded.
echo Output: %EXE_FILE%
pause