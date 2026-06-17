@echo off
title Push Project Galileo to GitHub
cls
echo ============================================================
echo   PROJECT GALILEO: GITHUB DEPLOYMENT PIPELINE
echo   Target: https://github.com/SparshBiswas-AI/Project-Galileo
echo ============================================================
echo.

:: 1. Verify we are in the correct directory
if not exist the_observatory.py (
    echo [ERROR] Could not find the_observatory.py!
    echo Please run this script inside: D:\Project_Galileo\data_generation
    echo.
    pause
    exit /b
)

:: 2. Initialize Git if not already done
if not exist .git (
    echo [1/5] Initializing local Git repository...
    git init
    echo.
) else (
    echo [1/5] Local Git repository already initialized.
    echo.
)

:: 3. Stage files (respecting .gitignore)
echo [2/5] Staging codebase...
git add .
echo.

:: 4. Create Initial Commit
echo [3/5] Creating initial commit...
git commit -m "Initial commit: 1D Hamiltonian Physics Engine with Symplectic Integration"
echo.

:: 5. Set default branch to main
echo [4/5] Setting main branch...
git branch -M main
echo.

:: 6. Setup Remote Origin pointing to SparshBiswas-AI
echo [5/5] Linking to GitHub repository...
git remote remove origin >nul 2>&1
git remote add origin https://github.com/SparshBiswas-AI/Project-Galileo.git
echo.

echo ============================================================
echo   CONFIGURATION READY
echo   Make sure you have created a PUBLIC repository named 
echo   "Project-Galileo" on your GitHub account before continuing.
echo ============================================================
echo.
pause

echo.
echo Pushing assets to remote branch (main)...
git push -u origin main

echo.
echo ============================================================
echo   DEPLOYMENT COMPLETE!
echo   Visit your repository: 
echo   https://github.com/SparshBiswas-AI/Project-Galileo
echo ============================================================
echo.
pause