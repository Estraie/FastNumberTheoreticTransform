@echo off
setlocal enabledelayedexpansion

set "MSYS2_ROOT=C:\msys64"
set "SRC=bitonic_sort.cpp"
set "OUT=bitonic_sort.exe"

set "PATH=%MSYS2_ROOT%\ucrt64\bin;%MSYS2_ROOT%\usr\bin;%PATH%"

echo [1/3] Checking compiler...
where mpicxx >nul 2>nul
if errorlevel 1 (
    echo ERROR: mpicxx not found.
    echo Please install it in MSYS2 UCRT64:
    echo   pacman -S mingw-w64-ucrt-x86_64-msmpi
    exit /b 1
)

if not exist "%SRC%" (
    echo ERROR: source file "%SRC%" not found.
    exit /b 1
)

echo [2/3] Compiling %SRC% ...
mpicxx -O2 -std=c++17 -DNDEBUG "%SRC%" -o "%OUT%"
if errorlevel 1 (
    echo ERROR: compilation failed.
    exit /b 1
)

echo [3/3] Build succeeded: %OUT%
echo.
echo Run example:
echo   mpiexec -n 8 %OUT% 1024 114514
echo.
endlocal