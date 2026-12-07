@echo off
title Cerrar guia EduRABSA
powershell.exe -NoProfile -Command "$studyIds = @(Get-NetTCPConnection -LocalPort 5002 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique); if ($studyIds.Count -eq 0) { Write-Host 'La guia ya esta cerrada.'; exit 0 }; foreach ($studyId in $studyIds) { $studyInfo = Get-CimInstance Win32_Process -Filter ('ProcessId = ' + $studyId); if ($studyInfo.Name -match '^python(w)?([0-9.]+)?\.exe$' -and $studyInfo.CommandLine -match 'app\.py') { Stop-Process -Id $studyId; Write-Host 'Guia de estudio cerrada.' } else { Write-Host 'El puerto pertenece a otro programa; no se cerro.' } }"
pause
