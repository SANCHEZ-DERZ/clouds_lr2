"""Package sources, input assignments, measurements and report; no dependencies."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root=Path(__file__).parent
files=[p for p in root.iterdir() if p.is_file() and p.suffix in {'.py','.json','.txt','.md'}]
files.append(root/'.gitignore')
files.append(root/'.gitattributes')
for folder in ['assignment','results','report']:
    files.extend(p for p in (root/folder).rglob('*') if p.is_file() and p.name!='manifest.json')
manifest={str(p.relative_to(root)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
(root/'results/manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
files.append(root/'results/manifest.json')
archive=root/'lab2_derznovenko.zip'
with ZipFile(archive,'w',ZIP_DEFLATED,compresslevel=6) as z:
    for p in files:
        z.write(p,'lab2_derznovenko/'+str(p.relative_to(root)))
with ZipFile(archive) as z:
    assert z.testzip() is None
print(f'Archive verified: {len(files)} files, {archive.stat().st_size/1024/1024:.2f} MiB')
