"""Persistent Fixed/Random pairing. Only successful durable recordings complete a pair."""
from pathlib import Path
from copy import deepcopy
import hashlib
import json


def appearance_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class AppearanceReplay:
    def __init__(self, config):
        import h5py
        self.rows = json.loads(Path(config['manifest']).read_text())
        self.by_id = {r['pair_id']: r for r in self.rows}
        if not self.rows or len(self.by_id) != len(self.rows):
            raise ValueError('empty or duplicate replay pair IDs')
        for r in self.rows:
            if appearance_hash(r['appearance']) != r['appearance_sha256']:
                raise ValueError('corrupt replay snapshot: ' + r['pair_id'])
        self.path = Path(config['ledger'])
        self.max_attempts = config.get('max_attempts', 10)
        self.attempts = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.done = set()
        for p in Path(config['output_dir']).rglob('episode_*.hdf5'):
            with h5py.File(p, 'r') as f:
                snap = json.loads(f['aux/appearance/snapshot'].asstr()[()])
                pair = snap['pairing']['pair_id']
                conditions = {k:v for k,v in snap.items() if k not in ('capture_gate', 'pairing', 'replay_verification')}
                if (pair not in self.by_id or pair in self.done or not f['aux'].attrs['success']
                        or appearance_hash(conditions) != self.by_id[pair]['appearance_sha256']):
                    raise ValueError('invalid/duplicate recovered pair: ' + pair)
                self.done.add(pair)
        self.current = None

    def next(self):
        candidates = [r for r in self.rows if r['pair_id'] not in self.done
                      and self.attempts.get(r['pair_id'], 0) < self.max_attempts]
        if not candidates:
            raise RuntimeError('Replay exhausted: pending pairs reached retry limit or all completed')
        self.current = deepcopy(candidates[0])
        key = self.current['pair_id']
        self.attempts[key] = self.attempts.get(key, 0) + 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.attempts, indent=2));tmp.replace(self.path)
        return deepcopy(self.current['appearance'])

    def saved(self):
        if self.current is None:
            raise RuntimeError('saved without active replay pair')
        self.done.add(self.current['pair_id'])

    def metadata(self):
        r = self.current
        return dict(pair_id=r['pair_id'], fixed_hdf5=r['fixed_hdf5'],
                    appearance_sha256=r['appearance_sha256'], attempt=self.attempts[r['pair_id']])
