@echo off
setlocal
title Cerrar dashboard ASSISTments
powershell.exe -NoProfile -Command "$serverIds = @(Get-NetTCPConnection -LocalPort 5004 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique); if ($serverIds.Count -eq 0) { Write-Host 'El dashboard ya esta cerrado.'; exit 0 }; foreach ($serverId in $serverIds) { try { $serverInfo = Get-CimInstance Win32_Process -Filter ('ProcessId = ' + $serverId) -ErrorAction Stop; if ($serverInfo.Name -notmatch '^python(w)?([0-9.]+)?\.exe$' -or $serverInfo.CommandLine -notmatch 'app\.py') { Write-Host 'El puerto 5004 pertenece a otro programa. No se ha cerrado.'; exit 1 }; Stop-Process -Id $serverId -ErrorAction Stop; Write-Host 'Dashboard ASSISTments cerrado correctamente.' } catch { Write-Host ('No se pudo cerrar el dashboard: ' + $_.Exception.Message); exit 1 } }"
echo.
pause
