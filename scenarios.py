"""Held-out manifests are committed and never used by training resets."""
import hashlib
import json
from pathlib import Path

SEED_DIR = Path(__file__).parent / 'seeds'


def load_seeds(split):
    seeds = json.loads((SEED_DIR / f'{split}.json').read_text())
    expected = {'validation': 500, 'final': 1000}[split]
    if len(seeds) != expected or len(set(seeds)) != expected:
        raise ValueError(f'Invalid {split} manifest')
    return seeds


def seed_digest(seeds):
    return hashlib.sha256(json.dumps(seeds).encode()).hexdigest()
