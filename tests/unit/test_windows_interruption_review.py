import io,json
from pathlib import Path
import pytest
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/client_demo'))
import windows_client
import client_console as app

def test_interrupted_child_blocks_subsequent_execution(tmp_path,monkeypatch):
 class Child:
  pid=321
  @property
  def stdout(self):
   def lines():
    yield 'synthetic execution fixture\n'
    raise KeyboardInterrupt
   return lines()
  def poll(self):return None
  def terminate(self):pass
  def wait(self,timeout=None):return 0
 monkeypatch.setattr(windows_client.subprocess,'Popen',lambda *a,**k:Child())
 cleanup=[]
 def owned_cleanup(args,**kwargs):
  cleanup.append(args)
  return SimpleNamespace(returncode=0,stdout='synthetic cleanup only',stderr='')
 monkeypatch.setattr(windows_client.subprocess,'run',owned_cleanup)
 monkeypatch.setattr(windows_client,'memory_snapshot',lambda:{})
 s=windows_client.Session(tmp_path)
 code,_=s.run('synthetic',['never-executed'])
 assert code==130
 assert s.blocked, 'An interrupted process tree must require review before another run'
 if windows_client.os.name=='nt':
  assert cleanup==[[str(Path(windows_client.os.environ['SystemRoot'])/'System32/taskkill.exe'),'/PID','321','/T','/F']]
 else:
  assert cleanup==[]


def test_studio_cannot_reset_interruption_by_creating_another_session(tmp_path):
 from pansegai.cli.studio import console_for
 instances=[]
 class Interrupted:
  def __init__(self,root):
   self.folder=root/'logs';self.folder.mkdir(exist_ok=True);self.cli='synthetic';self.blocked=False;instances.append(self)
  def event(self,*a,**k):pass
  def support(self):pass
  def run(self,*a,**k):self.blocked=True;return 130,''
 studio=app.Studio(tmp_path,Interrupted,console_for(file=io.StringIO(),no_color=True))
 studio.execute(['pansegai','missing.nii.gz','--out','first'])
 studio.execute(['clear'])
 studio.execute(['help'])
 with pytest.raises(ValueError,match='interrupted run'):
  studio.execute(['pansegai','missing.nii.gz','--out','second'])
 assert len(instances)==1
 assert studio.execute(['exit']) is False
