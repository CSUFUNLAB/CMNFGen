"""Verify the ordered test windows independently of the checkout location."""
from hashlib import sha256
import json
from pathlib import Path


def verify_test_keys(keys):
    data = Path(__file__).resolve().parents[2] / 'dataset' / 'data'
    relative = [(Path(source).relative_to(data).as_posix(), int(index)) for source, index in keys]
    digest = sha256(json.dumps(relative, ensure_ascii=False).encode()).hexdigest()
    if len(relative) != 429 or digest != '5b98f28caefb0cd09a63d5ed6675791cb42f7c7d188c156ffb9e123786da0cd7':
        raise ValueError('Unexpected Wi-Fi test window identities or order.')
