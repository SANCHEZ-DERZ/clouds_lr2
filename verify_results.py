"""Independent checks of saved experiment accounting and evaluator correctness."""
from pathlib import Path
import json
import numpy as np
from analyze import load

cfg=json.loads(Path('config.json').read_text(encoding='utf-8'))
d=load(Path('results/lookups.csv'))
e=load(Path('results/events.csv'))
assert len(d)==3*len(cfg['seeds'])*cfg['queries']*2
assert np.all(d['success']==((d['found']==d['target']) & (d['latency_ms']<=cfg['lookup_timeout_ms'])))
assert np.all((d['latency_ms']>=0)&(d['latency_ms']<=cfg['lookup_timeout_ms']))
assert np.all(d['messages']>=d['hops'])
assert np.all(d['hops']>=0)
for s in ['stable','churn','mass']:
    for seed in cfg['seeds']:
        a=d[(d['scenario']==s)&(d['seed']==seed)&(d['algorithm']=='Chord')]
        b=d[(d['scenario']==s)&(d['seed']==seed)&(d['algorithm']=='Ping-pong')]
        assert len(a)==len(b)==cfg['queries']
        for field in ['query','time_s','source','key','target']:
            assert np.array_equal(a[field],b[field]),field
        if s=='stable':
            assert np.all(a['success']==1)
        else:
            assert len(e[(e['scenario']==s)&(e['seed']==seed)&(e['kind']=='mass_leave')])==74
print(f'PASS: {len(d):,} records; paired workloads, deadlines, success accounting, failure events.')
