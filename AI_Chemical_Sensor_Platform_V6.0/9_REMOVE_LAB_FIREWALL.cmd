@echo off
setlocal
set "SCRIPT=%~dp0launcher\remove_lab_firewall.ps1"
powershell.exe -NoLogo -NoProfile -Command "Start-Process powershell.exe -Verb RunAs -Wait -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File','%SCRIPT%')"
