@echo off
setlocal DisableDelayedExpansion
title PanSegAI - Start
set "PQA_START_MODE=setup"
if "%~1"=="--verify" set "PQA_START_MODE=verify"
if not "%~1"=="" if not "%~1"=="--verify" goto usage
set "PQA_DELIVERY=%~dp0"
set "PQA_DEST=%~dp0"
set "PQA_PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
echo PanSegAI Windows client candidate 0.5.0
echo Preparing a short working folder if needed. Original delivery files are preserved.
"%PQA_PS%" -NoProfile -NonInteractive -Command ^
 "$ErrorActionPreference='Stop'; $source=[IO.Path]::GetFullPath($env:PQA_DELIVERY).TrimEnd('\'); $meta=Get-Content -Raw -LiteralPath (Join-Path $source 'WINDOWS_DELIVERY.json') | ConvertFrom-Json; if($meta.candidate_version -ne '0.5.0' -or $meta.candidate_build -ne 6){throw 'Wrong candidate identity.'};" ^
 "$target=$source; if($source.Length -gt 40){$target=Join-Path $env:SystemDrive ('P35w05b6u'+([Security.Principal.WindowsIdentity]::GetCurrent().User.Value.Split('-')[-1])); $marker=Join-Path $target '.windows-delivery-owner.json'; if(Test-Path -LiteralPath $target){if(-not(Test-Path -LiteralPath $marker)){throw 'The short working folder already exists and is not owned by this launcher. Nothing overwritten.'}; $owner=Get-Content -Raw -LiteralPath $marker | ConvertFrom-Json; if($owner.product -ne 'PanSegAI-Windows' -or $owner.version -ne '0.5.0' -or $owner.user_sid -ne [Security.Principal.WindowsIdentity]::GetCurrent().User.Value){throw 'Existing short folder has a different owner/version. Nothing overwritten.'}; if(-not(Test-Path -LiteralPath (Join-Path $target 'SETUP_WINDOWS.cmd'))){throw 'Prior short-folder copy is incomplete. Keep it for review; nothing overwritten.'}; $targetReceipt=Join-Path $target 'WINDOWS_DELIVERY.json'; function Read-DeliveryHash($p){$s=[IO.File]::OpenRead($p);$h=[Security.Cryptography.SHA256]::Create();try{return [BitConverter]::ToString($h.ComputeHash($s))}finally{$s.Dispose();$h.Dispose()}}; if(-not(Test-Path -LiteralPath $targetReceipt) -or (Read-DeliveryHash $targetReceipt) -ne (Read-DeliveryHash (Join-Path $source 'WINDOWS_DELIVERY.json'))){throw 'The short working folder contains a different build. Extract the new ZIP to a fresh short folder such as C:\PanSegAI-b6 and run SETUP.cmd there. Existing files were preserved.'}}else{if($env:PQA_START_MODE -eq 'verify'){throw 'Run SETUP.cmd first. No installed short working copy exists.'}; New-Item -ItemType Directory -Path $target | Out-Null; $acl=[Security.AccessControl.DirectorySecurity]::new(); $acl.SetAccessRuleProtection($true,$false); foreach($sid in @([Security.Principal.WindowsIdentity]::GetCurrent().User.Value,'S-1-5-32-544','S-1-5-18')){$acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new([Security.Principal.SecurityIdentifier]::new($sid),'FullControl','ContainerInherit,ObjectInherit','None','Allow'))}; [IO.Directory]::SetAccessControl($target,$acl); foreach($item in Get-ChildItem -LiteralPath $source -Force){if($item.Attributes -band [IO.FileAttributes]::ReparsePoint){throw 'Delivery cannot contain links.'}; Copy-Item -LiteralPath $item.FullName -Destination (Join-Path $target $item.Name) -Recurse -ErrorAction Stop}; @{product='PanSegAI-Windows';version='0.5.0';user_sid=[Security.Principal.WindowsIdentity]::GetCurrent().User.Value;source=$source} | ConvertTo-Json | Set-Content -LiteralPath $marker -Encoding UTF8}};" ^
 "[IO.File]::WriteAllText((Join-Path $source '.windows-short-target.txt'), $(if($target -eq $source){''}else{$target}),[Text.Encoding]::ASCII); $path=Join-Path $source '.windows-launch-target.txt'; [IO.File]::WriteAllText($path, $(if($target -eq $source){'0'}else{'1'}))"
if errorlevel 1 goto failed
set /p "PQA_FALLBACK="<"%~dp0.windows-launch-target.txt"
if "%PQA_FALLBACK%"=="1" set /p "PQA_DEST="<"%~dp0.windows-short-target.txt"
if errorlevel 1 goto failed
echo Working folder: "%PQA_DEST%"
if "%PQA_START_MODE%"=="verify" goto verify
call "%PQA_DEST%\SETUP_WINDOWS.cmd" --no-pause
set "PQA_CODE=%ERRORLEVEL%"
echo.
echo PanSegAI closed with exit %PQA_CODE%. Logs remain in the working folder.
if not "%PQA_CODE%"=="0" pause
exit /b %PQA_CODE%
:verify
if not exist "%PQA_DEST%\.venv-client\Scripts\python.exe" goto missing
"%PQA_DEST%\.venv-client\Scripts\python.exe" "%PQA_DEST%\scripts\client_demo\verify_windows_build.py"
set "PQA_CODE=%ERRORLEVEL%"
echo Verification exit: %PQA_CODE%. Keep the recorded evidence.
pause
exit /b %PQA_CODE%
:missing
echo Run SETUP.cmd first. No verification or model execution started.
pause
exit /b 2
:usage
echo Use SETUP.cmd, OPEN_PANSEGAI.cmd or VERIFY_WINDOWS.cmd.
exit /b 2
:failed
echo Setup stopped. Keep the error above. No security setting was changed.
pause
exit /b 2
