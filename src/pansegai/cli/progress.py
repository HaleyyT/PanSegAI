"""Optional presentation events at actual engine boundaries; never inferred ETA."""
import json
import os
from pathlib import Path
from time import time

def emit(stage,status):
    path=os.environ.get('PANSEGAI_PROGRESS_FILE')
    if not path:return
    if stage not in (1,2,3,4) or status not in {'start','complete'}:
        raise ValueError('Unknown presentation progress event')
    # Presentation transport must not change scientific execution or receipts.
    try:
        with Path(path).open('a',encoding='utf-8') as f:
            f.write(json.dumps({'stage':stage,'status':status,'unix_time':time()})+'\n')
    except OSError:
        pass
