from pathlib import Path
from datetime import datetime, timedelta
from backend.core.config import UPLOADS, RESULTS
cutoff=datetime.now()-timedelta(hours=24)
for folder in (UPLOADS,RESULTS):
    for item in folder.iterdir():
        if item.is_file() and datetime.fromtimestamp(item.stat().st_mtime)<cutoff: item.unlink()
print('Expired local analysis artifacts removed.')
