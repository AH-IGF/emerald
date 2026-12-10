@echo off

rem Shared Python configuration for every application in this directory.
rem On a new computer, update only this path (or define EMORAL_PYTHON).
if defined EMORAL_PYTHON (
    set "ENV_PYTHON=%EMORAL_PYTHON%"
) else (
    set "ENV_PYTHON=%USERPROFILE%\miniconda3\envs\emerald\python.exe"
)
