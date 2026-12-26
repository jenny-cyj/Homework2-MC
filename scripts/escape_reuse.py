"""Recognize the published E1 reference copies without relying on filesystem links."""
import hashlib
import json
from pathlib import Path


_REFERENCES=json.loads(Path(__file__).with_suffix('.json').read_text())


def reused(folder):
    if folder.is_symlink():
        return True
    # A fresh run can use the very same layout names. Never omit it on name alone.
    record=_REFERENCES.get('/'.join(folder.parts[-4:]))
    if not record:
        return False
    expected=record['sha256']
    if hashlib.sha256((folder/'result.json').read_bytes()).hexdigest()!=expected['result.json']:
        return False
    for k in ('spec.json','trace.jsonl'):
        if hashlib.sha256((folder/k).read_bytes()).hexdigest()!=expected[k]:
            raise ValueError(f'Changed replay reference {folder}/{k}')
    return True
