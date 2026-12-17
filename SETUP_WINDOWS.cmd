@echo off
setlocal DisableDelayedExpansion
title PanSegAI Windows setup candidate 0.5.0
set "PQA_ROOT=%~dp0"
set "PQA_ID=%RANDOM%-%RANDOM%-%RANDOM%"
set "PQA_LOG=%~dp0bootstrap-logs\%PQA_ID%"
set "PQA_CACHE=%LOCALAPPDATA%\PanSegAI\bootstrap-0.5.0"
set "PQA_MODE=setup"
set "PQA_EXIT=1"
set "PQA_PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if exist "%SystemRoot%\Sysnative\WindowsPowerShell\v1.0\powershell.exe" set "PQA_PS=%SystemRoot%\Sysnative\WindowsPowerShell\v1.0\powershell.exe"
if "%~1"=="--no-pause" set "PQA_MODE=setup"
if "%~1"=="--check-only" set "PQA_MODE=check"
if "%~1"=="--prerequisites-only" set "PQA_MODE=prerequisites"
if "%~1"=="--open" set "PQA_MODE=open"
if "%~1"=="--rehearse" set "PQA_MODE=rehearse"
if not "%~1"=="" if not "%~1"=="--no-pause" if "%PQA_MODE%"=="setup" goto usage
set "PYTHONHOME="
set "PYTHONPATH="
set "PANSEGAI_ROUTES_CONFIG="
set "PANSEGAI_OFFLINE="
echo PanSegAI bootstrap CANDIDATE 0.5.0 - not a validated client release.
echo Local client launch/menu changes. Model seals and dependency pins are unchanged.
echo Mode: %PQA_MODE%

rem Short, ordinary inline PowerShell commands; no policy or elevation changes.
"%PQA_PS%" -NoProfile -NonInteractive -Command ^
 "trap { ('Attempt '+$env:PQA_ID+': '+($_ | Out-String)) | Add-Content -LiteralPath (Join-Path $env:PQA_ROOT 'bootstrap-errors.txt'); exit 1 }; $ErrorActionPreference='Stop'; $root=[IO.Path]::GetFullPath($env:PQA_ROOT).TrimEnd('\');" ^
 "if(-not [Environment]::Is64BitOperatingSystem -or ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64' -and $env:PROCESSOR_ARCHITEW6432 -ne 'AMD64')){throw 'Use Windows Intel/AMD x64; ARM and 32-bit Windows are unsupported.'};" ^
 "if($root.Length -gt 40){throw 'This release has a Windows path-length defect. Extract to a fresh short folder such as C:\PanSegAI (at most 40 characters). No settings changed.'};" ^
 "if(-not (Test-Path -LiteralPath (Join-Path $root 'start.py'))){throw 'Put these candidate files beside start.py in the extracted software folder.'};" ^
 "$release=Get-Content -Raw -LiteralPath (Join-Path $root 'SOFTWARE_RELEASE.json') | ConvertFrom-Json; if($release.software_version -ne '0.3.8' -or $release.source_commit -ne '0868a6363b635ccc78fef502bc9ebca6698b126f'){throw 'This candidate is only for the preserved ClientQA 0.3.8 commit.'};" ^
 "if(Test-Path -LiteralPath $env:PQA_CACHE){if((Get-Item -LiteralPath $env:PQA_CACHE).Attributes -band [IO.FileAttributes]::ReparsePoint){throw 'Runtime cache must not be a junction or symbolic link.'}; if(-not (Test-Path -LiteralPath (Join-Path $env:PQA_CACHE 'owner.json'))){throw 'Existing runtime directory is not owned by this bootstrap; nothing adopted.'}}else{New-Item -ItemType Directory -Path $env:PQA_CACHE | Out-Null; @{product='PanSegAI-bootstrap';schema_version=1} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $env:PQA_CACHE 'owner.json') -Encoding UTF8};" ^
 "$owner=Get-Content -Raw -LiteralPath (Join-Path $env:PQA_CACHE 'owner.json') | ConvertFrom-Json; if($owner.product -ne 'PanSegAI-bootstrap' -or $owner.schema_version -ne 1){throw 'Runtime cache ownership mismatch.'};" ^
 "$lock=Join-Path $env:PQA_CACHE 'bootstrap.lock'; $s=[IO.File]::Open($lock,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None); try{$bytes=[Text.Encoding]::UTF8.GetBytes($env:PQA_ID);$s.Write($bytes,0,$bytes.Length)}finally{$s.Dispose()}; New-Item -ItemType Directory -Path $env:PQA_LOG | Out-Null;" ^
 "@{bootstrap_version='0.5.0';source_commit=$release.source_commit;mode=$env:PQA_MODE;started=(Get-Date).ToString('o');modifies_application_source=$false;model_execution_started=$false} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $env:PQA_LOG 'start.json') -Encoding UTF8"
set "PQA_EXIT=%ERRORLEVEL%"
if not "%PQA_EXIT%"=="0" goto finish

rem Reuse registered Python 3.11 x64. Only install when no compatible runtime exists.
"%PQA_PS%" -NoProfile -NonInteractive -Command ^
 "trap { ('Attempt '+$env:PQA_ID+': '+($_ | Out-String)) | Add-Content -LiteralPath (Join-Path $env:PQA_ROOT 'bootstrap-errors.txt'); exit 1 }; $ErrorActionPreference='Stop'; function Read-Sha256($path){$s=[IO.File]::OpenRead($path);$h=[Security.Cryptography.SHA256]::Create();try{return [BitConverter]::ToString($h.ComputeHash($s)).Replace('-','').ToLowerInvariant()}finally{$h.Dispose();$s.Dispose()}}; $probe='import sys,struct,venv,ensurepip; assert sys.version_info[:2]==(3,11) and struct.calcsize(''P'')==8; print(sys.executable)';" ^
 "function Probe-Python($exe,$launcher){try{if($launcher){$out=@(& $exe -3.11 -c $probe 2>$null)}else{$out=@(& $exe -c $probe 2>$null)}; if($LASTEXITCODE -eq 0 -and $out.Count -eq 1 -and (Test-Path -LiteralPath ([string]$out[0]))){return ([string]$out[0]).Trim()}}catch{}; return $null};" ^
 "$python=$null; $py=Get-Command py.exe -CommandType Application -ErrorAction SilentlyContinue; if($py){$python=Probe-Python $py.Source $true};" ^
 "$previous=Join-Path $env:LOCALAPPDATA 'PanSegAI\bootstrap-0.3.0'; if(-not $python -and (Test-Path -LiteralPath (Join-Path $previous 'owner.json')) -and -not ((Get-Item -LiteralPath $previous).Attributes -band [IO.FileAttributes]::ReparsePoint)){$prior=Get-Content -Raw -LiteralPath (Join-Path $previous 'owner.json') | ConvertFrom-Json; if($prior.product -eq 'PanSegAI-bootstrap' -and $prior.schema_version -eq 1){$priorPython=Join-Path $previous 'python311\python.exe'; if(Test-Path -LiteralPath $priorPython){$python=Probe-Python $priorPython $false}}}; $target=Join-Path $env:PQA_CACHE 'python311'; if(-not $python){foreach($exe in @((Join-Path $target 'python.exe'),(Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\python.exe'))){if(Test-Path -LiteralPath $exe){$python=Probe-Python $exe $false; if($python){break}}}}; $action='reused'; @{ready=[bool]$python;executable=$python;stage='before-automatic-install'} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $env:PQA_LOG 'python-before.json') -Encoding UTF8;" ^
 "if(-not $python -and $env:PQA_MODE -in @('setup','prerequisites')){$action='installed'; $installer=Join-Path $env:PQA_CACHE 'python-3.11.9-amd64.exe'; $hash='5ee42c4eee1e6b4464bb23722f90b45303f79442df63083f05322f1785f5fdde';" ^
 "if(-not (Test-Path -LiteralPath $installer)){[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $part=$installer+'.'+$env:PQA_ID+'.partial'; Invoke-WebRequest -UseBasicParsing -Uri 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe' -OutFile $part -TimeoutSec 120; if((Read-Sha256 $part) -ne $hash){throw 'Python download SHA256 mismatch; not executed.'}; Move-Item -LiteralPath $part -Destination $installer};" ^
 "if((Read-Sha256 $installer) -ne $hash){throw 'Cached Python installer SHA256 mismatch; not executed.'}; Import-Module (Join-Path $PSHOME 'Modules/Microsoft.PowerShell.Security/Microsoft.PowerShell.Security.psd1') -ErrorAction Stop; $sig=Microsoft.PowerShell.Security\Get-AuthenticodeSignature -LiteralPath $installer; if($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'Python Software Foundation'){throw 'Python installer signature/publisher not verified; not executed.'};" ^
 "$arguments=@('/quiet','/norestart','InstallAllUsers=0',('TargetDir='+[char]34+$target+[char]34),'PrependPath=0','AppendPath=0','Include_launcher=0','AssociateFiles=0','Shortcuts=0','Include_test=0','Include_doc=0','Include_tcltk=0','Include_pip=1','/log',([char]34+(Join-Path $env:PQA_LOG 'python-install.log')+[char]34));" ^
 "Write-Host 'Installing the verified Python 3.11.9 runtime for this user...'; $p=Start-Process -FilePath $installer -ArgumentList $arguments -Wait -PassThru -WindowStyle Hidden; @{exit_code=$p.ExitCode;sha256=$hash;publisher=$sig.SignerCertificate.Subject;arguments=$arguments} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $env:PQA_LOG 'python-installer-result.json') -Encoding UTF8; if($p.ExitCode -ne 0){throw ('Python installer failed or needs a restart; exit '+$p.ExitCode+'. Keep the installer log. No reboot requested by this bootstrap.')}; $python=Probe-Python (Join-Path $target 'python.exe') $false; if(-not $python){throw 'Installed Python failed its version/x64/venv/pip check.'}};" ^
 "@{ready=[bool]$python;executable=$python;action=if($python){$action}else{'missing'};required='Python 3.11 x64 with venv and ensurepip'} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $env:PQA_LOG 'python.json') -Encoding UTF8; if($python){Write-Host ('Python ready: '+$python)}else{Write-Host 'Python missing; this mode does not install it.'}"
set "PQA_EXIT=%ERRORLEVEL%"
if not "%PQA_EXIT%"=="0" goto finish

rem Node is private to the application. QA uses node.exe; npm/MSI are not required.
"%PQA_PS%" -NoProfile -NonInteractive -Command ^
 "trap { ('Attempt '+$env:PQA_ID+': '+($_ | Out-String)) | Add-Content -LiteralPath (Join-Path $env:PQA_ROOT 'bootstrap-errors.txt'); exit 1 }; $ErrorActionPreference='Stop'; function Read-Sha256($path){$s=[IO.File]::OpenRead($path);$h=[Security.Cryptography.SHA256]::Create();try{return [BitConverter]::ToString($h.ComputeHash($s)).Replace('-','').ToLowerInvariant()}finally{$h.Dispose();$s.Dispose()}}; $dir=Join-Path $env:PQA_CACHE 'node-24.22.1'; $node=Join-Path $dir 'node.exe'; $exeHash='d702daa815eabbff763c7d3808e235cf031cf2ca70211b56847bc72f51e240e5'; $zipHash='d2046d28c2c3dcd211ac5145c0bf30e2047ef9dfb306693c8c6e2eccd8b95fa5'; $action='reused'; @{ready=(Test-Path -LiteralPath $node);stage='before-private-node-prepare'} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $env:PQA_LOG 'node-before.json') -Encoding UTF8;" ^
 "if(-not (Test-Path -LiteralPath $node) -and $env:PQA_MODE -in @('setup','prerequisites')){$action='extracted'; $zip=Join-Path $env:PQA_CACHE 'node-v24.22.1-win-x64.zip';" ^
 "if(-not (Test-Path -LiteralPath $zip)){[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $part=$zip+'.'+$env:PQA_ID+'.partial'; Invoke-WebRequest -UseBasicParsing -Uri 'https://nodejs.org/dist/v24.22.1/node-v24.22.1-win-x64.zip' -OutFile $part -TimeoutSec 120; if((Read-Sha256 $part) -ne $zipHash){throw 'Node download SHA256 mismatch; nothing extracted.'}; Move-Item -LiteralPath $part -Destination $zip};" ^
 "if((Read-Sha256 $zip) -ne $zipHash){throw 'Cached Node archive SHA256 mismatch; nothing extracted.'}; New-Item -ItemType Directory -Path $dir -Force | Out-Null; Add-Type -AssemblyName System.IO.Compression.FileSystem; $archive=[IO.Compression.ZipFile]::OpenRead($zip);" ^
 "try{$entry=$archive.GetEntry('node-v24.22.1-win-x64/node.exe'); if(-not $entry){throw 'Pinned Node executable missing from archive.'}; $part=$node+'.'+$env:PQA_ID+'.partial'; [IO.Compression.ZipFileExtensions]::ExtractToFile($entry,$part,$false); if((Read-Sha256 $part) -ne $exeHash){throw 'Extracted Node executable SHA256 mismatch; not executed.'}; Move-Item -LiteralPath $part -Destination $node; $license=$archive.GetEntry('node-v24.22.1-win-x64/LICENSE'); if(-not $license){throw 'Node license missing.'}; if(-not (Test-Path -LiteralPath (Join-Path $dir 'LICENSE'))){[IO.Compression.ZipFileExtensions]::ExtractToFile($license,(Join-Path $dir 'LICENSE'),$false)}}finally{$archive.Dispose()}};" ^
 "$ready=Test-Path -LiteralPath $node; if($ready){if((Read-Sha256 $node) -ne $exeHash){throw 'Private Node executable changed; not executed. Preserve it for inspection.'}; $version=& $node --version; if($LASTEXITCODE -ne 0 -or $version -ne 'v24.22.1'){throw 'Private Node version check failed.'}; $arch=& $node -p process.arch; if($LASTEXITCODE -ne 0 -or $arch -ne 'x64'){throw 'Private Node architecture check failed.'}; Write-Host ('Node ready: '+$version+' x64 (private copy)')};" ^
 "@{ready=[bool]$ready;executable=$node;action=if($ready){$action}else{'missing'};version='24.22.1';executable_sha256=$exeHash;archive_sha256=$zipHash} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $env:PQA_LOG 'node.json') -Encoding UTF8"
set "PQA_EXIT=%ERRORLEVEL%"
if not "%PQA_EXIT%"=="0" goto finish

rem Run the received entry point with a process-local runtime PATH.
"%PQA_PS%" -NoProfile -Command ^
 "trap { ('Attempt '+$env:PQA_ID+': '+($_ | Out-String)) | Add-Content -LiteralPath (Join-Path $env:PQA_ROOT 'bootstrap-errors.txt'); exit 1 }; $ErrorActionPreference='Stop'; $python=Get-Content -Raw -LiteralPath (Join-Path $env:PQA_LOG 'python.json') | ConvertFrom-Json; $node=Get-Content -Raw -LiteralPath (Join-Path $env:PQA_LOG 'node.json') | ConvertFrom-Json;" ^
 "if(-not $python.ready -or -not $node.ready){Write-Host 'PREREQUISITES_MISSING. Run SETUP_WINDOWS.cmd while online; no app/model was run.'; exit 2};" ^
 "$state=@{schema_version=1;bootstrap_version='0.5.0';python=$python;node=$node;verified=(Get-Date).ToString('o');log_directory=$env:PQA_LOG}; $state | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $env:PQA_ROOT '.pansegai-bootstrap.json') -Encoding UTF8;" ^
 "if($env:PQA_MODE -in @('check','prerequisites')){Write-Host 'PREREQUISITES_READY_ONLY. PanSegAI setup and inference have NOT run.'; exit 0};" ^
 "if($env:PQA_MODE -eq 'rehearse'){$adapters=@(Get-NetAdapter -Physical -ErrorAction Stop); if($adapters.Count -eq 0 -or @($adapters | Where-Object {$_.Status -notin @('Disconnected','Disabled','Not Present')}).Count -gt 0){throw 'Physical offline state not confirmed. Turn Wi-Fi off and unplug Ethernet, then retry.'}};" ^
 "$env:PATH=(Split-Path -Parent $python.executable)+';'+(Split-Path -Parent $node.executable)+';'+$env:PATH; Set-Location -LiteralPath $env:PQA_ROOT; $entry=Join-Path $env:PQA_ROOT 'start.py';" ^
 "$runtimeLock=Join-Path $env:PQA_CACHE 'bootstrap.lock'; if((Test-Path -LiteralPath $runtimeLock) -and [IO.File]::ReadAllText($runtimeLock) -eq $env:PQA_ID){Remove-Item -LiteralPath $runtimeLock};" ^
 "if($env:PQA_MODE -eq 'setup'){& $python.executable (Join-Path $env:PQA_ROOT 'scripts/client_demo/windows_client.py') setup}elseif($env:PQA_MODE -eq 'open'){& (Join-Path $env:PQA_ROOT '.venv-client/Scripts/python.exe') (Join-Path $env:PQA_ROOT 'scripts/client_demo/client_console.py')}else{& $python.executable $entry acceptance --include-ct}; exit $LASTEXITCODE"
set "PQA_EXIT=%ERRORLEVEL%"
goto finish

:usage
echo Usage: SETUP_WINDOWS.cmd [--check-only / --prerequisites-only / --open / --rehearse] [--no-pause]
set "PQA_EXIT=2"

:finish
rem Remove only this attempt's own lock, never another attempt's lock or runtime.
"%PQA_PS%" -NoProfile -NonInteractive -Command "$lock=Join-Path $env:PQA_CACHE 'bootstrap.lock'; if((Test-Path -LiteralPath $lock) -and [IO.File]::ReadAllText($lock) -eq $env:PQA_ID){Remove-Item -LiteralPath $lock}"
echo.
"%PQA_PS%" -NoProfile -NonInteractive -Command "if(Test-Path -LiteralPath $env:PQA_LOG){@{exit_code=[int]$env:PQA_EXIT;attempt=$env:PQA_ID;mode=$env:PQA_MODE;finished=(Get-Date).ToString('o')} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $env:PQA_LOG 'exit.json') -Encoding UTF8}"
echo BOOTSTRAP_EXIT=%PQA_EXIT%
echo Evidence folder: "%PQA_LOG%"
if not "%PQA_EXIT%"=="0" echo Keep the error and logs. No dependency/model/security guard was weakened.
if not "%~1"=="--no-pause" if not "%~2"=="--no-pause" pause
exit /b %PQA_EXIT%
