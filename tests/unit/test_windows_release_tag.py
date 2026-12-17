"""The existing release QA gate must accept the actual Windows prerelease tag."""
import os
from pathlib import Path
import pytest
@pytest.mark.parametrize('tag,accepted',[
 ('v0.3.8',True),('v0.3.8-qa.20261029',True),
 ('v0.3.8-windows.0.5.0-build3.20261103',True),
 ('v0.3.8-windows.0.5.0-build4.20261103',True),
 ('v0.3.8-windows.0.5.0-build6.20261103',True),
 ('v0.3.9-windows.0.5.0-build3.20261103',False),
 ('v0.3.8-windows.0.5.0-build3.2026110',False),
 ('v0.3.8-windows.0.5.0-build3.20261103-extra',False)])
def test_actual_release_workflow_tag_gate(monkeypatch,tag,accepted):
 root=Path(__file__).resolve().parents[2]
 text=(root/'docs/upstream_workflows/release-qa.yml').read_text()
 code=text.split('        shell: python\n        run: |\n',1)[1].split('      - name:',1)[0]
 code='\n'.join(line[10:] for line in code.splitlines())
 monkeypatch.chdir(root);monkeypatch.setenv('GITHUB_REF_TYPE','tag');monkeypatch.setenv('GITHUB_REF_NAME',tag)
 if accepted:exec(compile(code,'release-qa tag gate','exec'),{})
 else:
  with pytest.raises(AssertionError):exec(compile(code,'release-qa tag gate','exec'),{})
