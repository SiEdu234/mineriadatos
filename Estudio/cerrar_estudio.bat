@echo off
title Cerrar taller ASSISTments
powershell.exe -NoProfile -Command "$ids = @(Get-NetTCPConnection -LocalPort 5005 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique); if ($ids.Count -eq 0) { Write-Host 'El taller ya esta cerrado.'; exit 0 }; foreach ($id in $ids) { $info = Get-CimInstance Win32_Process -Filter ('ProcessId = ' + $id); if ($info.Name -match '^python(w)?([0-9.]+)?\.exe$' -and $info.CommandLine -match 'app\.py') { Stop-Process -Id $id; Write-Host 'Taller de estudio cerrado.' } else { Write-Host 'El puerto 5005 pertenece a otro programa; no se cerro.' } }"
pause
