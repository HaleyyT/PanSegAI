"""Execute the actual launcher receipt guard on Windows temporary fixtures."""
import json,os,subprocess
from pathlib import Path
import pytest
@pytest.mark.parametrize('kind,expected',[('same',0),('older',1),('missing',1),('changed',1)])
def test_actual_launcher_rejects_other_build_without_modifying_files(tmp_path,kind,expected):
 if os.name!='nt':pytest.skip('Native PowerShell launcher receipt guard requires Windows')
 root=Path(__file__).resolve().parents[2]
 text=(root/'START_WINDOWS.cmd').read_text()
 begin=text.index("$targetReceipt=Join-Path $target 'WINDOWS_DELIVERY.json'")
 end=text.index("Existing files were preserved.'}",begin)+len("Existing files were preserved.'}")
 guard=text[begin:end]
 source=tmp_path/'new';target=tmp_path/'existing';source.mkdir();target.mkdir()
 receipt=json.dumps({'candidate_version':'0.5.0','candidate_build':4})
 (source/'WINDOWS_DELIVERY.json').write_text(receipt)
 if kind!='missing':(target/'WINDOWS_DELIVERY.json').write_text(receipt if kind=='same' else json.dumps({'candidate_version':'0.5.0','candidate_build':3}) if kind=='older' else receipt+' ')
 keep=target/'existing-results.txt';keep.write_bytes(b'preserve prior results')
 before={p.name:p.read_bytes() for p in target.iterdir()}
 env=os.environ.copy();env.update(PANSEGAI_TEST_SOURCE=str(source),PANSEGAI_TEST_TARGET=str(target))
 ps=Path(os.environ['SystemRoot'])/'System32/WindowsPowerShell/v1.0/powershell.exe'
 script="$ErrorActionPreference='Stop';$source=$env:PANSEGAI_TEST_SOURCE;$target=$env:PANSEGAI_TEST_TARGET;try{"+guard+";exit 0}catch{Write-Output $_;exit 1}"
 result=subprocess.run([str(ps),'-NoProfile','-NonInteractive','-Command',script],env=env,capture_output=True,text=True,timeout=30)
 assert result.returncode==expected,(result.stdout,result.stderr)
 assert before=={p.name:p.read_bytes() for p in target.iterdir()}
 if expected:assert 'different build' in result.stdout
