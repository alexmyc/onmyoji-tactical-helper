@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title OnmyojiHelper - Multi-Edition Release Builder

if not "%~1"=="" (
    python build_release.py %*
    goto :done
)

echo ============================================================================
echo   Onmyoji Tactical Helper - Multi-Profile Release Builder
echo ============================================================================
echo   [1] Hardened Full Edition ^(with Local LLM^)
echo       - dist\OnmyojiHelper_Hardened_Full
echo       - Cython .pyd + WARNING log + whitelist .env + best.pt + local .gguf
echo.
echo   [2] Hardened Lite Edition ^(No LLM^)
echo       - dist\OnmyojiHelper_Hardened_Lite
echo       - Cython .pyd + whitelist .env + best.pt + excludes llama_cpp + Rule Tier
echo.
echo   [3] Offline Evaluation Sandbox
echo       - dist\OnmyojiHelper_Evaluation_Sandbox + OnmyojiHelper_EvalSandbox_Win64.zip + .sha256
echo       - Cython .pyd + ZERO .env + No UAC + auto-opens Offline Demo on click
echo.
echo   [4] Standard Full Edition ^(Unencrypted + Local LLM^)
echo       - dist\OnmyojiHelper_Standard_Full
echo       - Standard Python modules ^(no Cython^) + local .env + best.pt + local .gguf
echo ============================================================================
set "choice="
set /p choice=Select edition [1-4, press Enter for default 3 (Offline Evaluation Sandbox)]: 

if "%choice%"=="1" (
    python build_release.py --profile hardened-full --workers 2
) else if "%choice%"=="2" (
    python build_release.py --profile hardened-lite --workers 2
) else if "%choice%"=="4" (
    python build_release.py --profile standard-full --workers 2
) else (
    python build_release.py --profile eval-sandbox --workers 2
)

:done
echo.
pause
endlocal
