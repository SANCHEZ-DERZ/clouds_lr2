"""Discrete epoch simulator. All times are simulated; no sleeps/network calls.

Underlay: implicit undirected complete graph, symmetric seeded link delays.
Only initialization and the evaluator know the global ordered membership.
Chord routing/maintenance consult local tables and remote RPC responses only.
"""
from __future__ import annotations
import argparse
import bisect
import csv
import json
from pathlib import Path
import numpy as np


class Network:
    def __init__(self, cfg, seed):
        self.cfg = cfg
        self.n = cfg['nodes']
        self.mod = 1 << cfg['bits']
        rng = np.random.default_rng(seed)
        self.ids = np.sort(rng.choice(self.mod, self.n, replace=False)).tolist()
        self.active = np.ones(self.n, dtype=bool)
        d = rng.uniform(2, 6, (self.n, self.n))
        self.delay = (d + d.T) / 2
        np.fill_diagonal(self.delay, 0)
        self.fingers = [[self.initial_owner((x + (1 << j)) % self.mod)
                         for j in range(cfg['bits'])] for x in self.ids]
        self.succ = [[(i + j) % self.n for j in range(1, cfg['successors']+1)]
                     for i in range(self.n)]
        self.pred = [(i-1) % self.n for i in range(self.n)]
        self.fix = np.zeros(self.n, dtype=int)

    def initial_owner(self, key):
        return bisect.bisect_left(self.ids, key) % self.n

    def distance(self, a, b):
        return (b-a) % self.mod

    def lookup(self, source, key):
        """Returns candidate, forward hops, all messages, end-to-end ms.

        Dead contacts are discovered by an attempted RPC, never free filtering.
        A final result travels directly back to the initiator on the underlay.
        """
        current, hops, messages, elapsed = int(source), 0, 0, 0.0
        visited = set()
        for _ in range(self.n):
            if self.ids[current] == key:
                break
            if current in visited:
                return -1, hops, messages, elapsed
            visited.add(current)
            successors = self.succ[current]
            successor = None
            # Probe the successor list in order; an ACK is a real message.
            for candidate in successors:
                messages += 1
                if self.active[candidate]:
                    messages += 1
                    elapsed += 2*self.delay[current, candidate]
                    successor = candidate
                    break
                elapsed += self.cfg['rpc_timeout_ms']
            if successor is None:
                return -1, hops, messages, elapsed
            reach = self.distance(self.ids[current], key)
            end = self.distance(self.ids[current], self.ids[successor])
            if 0 < reach <= end:
                nxt = successor
            else:
                candidates = sorted(set(self.fingers[current] + successors),
                    key=lambda v: self.distance(self.ids[current], self.ids[v]), reverse=True)
                nxt = successor
                for v in candidates:
                    if v == current or not 0 < self.distance(self.ids[current], self.ids[v]) < reach:
                        continue
                    messages += 1
                    if self.active[v]:
                        messages += 1
                        elapsed += 2*self.delay[current, v]
                        nxt = v
                        break
                    elapsed += self.cfg['rpc_timeout_ms']
            messages += 1
            hops += 1
            elapsed += self.delay[current, nxt]
            current = nxt
            if elapsed >= self.cfg['lookup_timeout_ms']:
                return -1, hops, messages, self.cfg['lookup_timeout_ms']
            if 0 < reach <= end:
                break
        if current != source:
            messages += 1
            elapsed += self.delay[current, source]
        return current, hops, messages, elapsed

    def maintain(self, rng):
        """One stabilize/notify and one routed fix_finger per live node.
        Counters include requests, replies, failed probes and routed fix traffic.
        Membership changes are applied only between epochs.
        """
        count = 0
        for u in rng.permutation(self.n):
            u = int(u)
            if not self.active[u]:
                continue
            if self.pred[u] is not None:
                count += 1
                if self.active[self.pred[u]]:
                    count += 1
                else:
                    self.pred[u] = None
            s = None
            for v in self.succ[u]:
                count += 1
                if self.active[v]:
                    count += 1
                    s = v
                    break
            if s is None:
                # Fallback to locally cached fingers, never the global live set.
                for v in self.fingers[u]:
                    count += 1
                    if self.active[v] and v != u:
                        count += 1
                        s = v
                        break
            if s is None:
                continue
            p = self.pred[s]  # returned by the successful stabilize RPC
            if p is not None and 0 < self.distance(self.ids[u], self.ids[p]) < self.distance(self.ids[u], self.ids[s]):
                count += 1
                if self.active[p]:
                    count += 1
                    s = p
            # get successor list + notify are two request/reply RPCs.
            count += 4
            local = [s] + self.succ[s]
            self.succ[u] = list(dict.fromkeys(v for v in local if v != u))[:self.cfg['successors']]
            old = self.pred[s]
            if old is None or 0 < self.distance(self.ids[old], self.ids[u]) < self.distance(self.ids[old], self.ids[s]):
                self.pred[s] = u
            j = int(self.fix[u])
            candidate, _, msgs, ms = self.lookup(u, (self.ids[u]+(1 << j)) % self.mod)
            count += msgs
            if candidate >= 0 and ms <= self.cfg['lookup_timeout_ms']:
                self.fingers[u][j] = candidate
            self.fix[u] = (j+1) % self.cfg['bits']
        return count

    def state(self):
        # Count slots (not unique addresses); duplicate finger entries occupy slots.
        return float(np.mean([len(self.fingers[u])+len(self.succ[u])+(self.pred[u] is not None)
                              for u in range(self.n) if self.active[u]]))


def pingpong(net, source, target, rng):
    """Sequential random probing without replacement; PING/negative PONG.
    A node can answer whether it owns the key; target is evaluator's local predicate.
    It is not used to select the next peer. Offline peers cost a timeout.
    """
    if source == target:
        return target, 0, 0, 0.0
    order = rng.permutation(net.n)
    order = order[order != source]
    alive = net.active[order]
    costs = np.where(alive, 2*net.delay[source, order], net.cfg['rpc_timeout_ms'])
    times = np.cumsum(costs)
    pos = int(np.flatnonzero(order == target)[0])
    end = int(np.searchsorted(times, net.cfg['lookup_timeout_ms'], side='right'))
    if pos < end:
        live = int(alive[:pos+1].sum())
        dead = pos+1-live
        return target, 2*live-1, 2*live+dead, float(times[pos])
    live = int(alive[:end].sum())
    dead = end-live
    # One last request is in flight when the global deadline expires.
    return -1, 2*live+int(end < len(order) and alive[end]), 2*live+dead+int(end < len(order)), float(net.cfg['lookup_timeout_ms'])


def run(cfg, output):
    output.mkdir(parents=True, exist_ok=True)
    rows_path = output / 'lookups.csv'
    epochs_path = output / 'epochs.csv'
    events_path = output / 'events.csv'
    with rows_path.open('w', newline='', encoding='utf-8') as f, epochs_path.open('w', newline='', encoding='utf-8') as g, events_path.open('w', newline='', encoding='utf-8') as h:
        w, e, ev = csv.writer(f), csv.writer(g), csv.writer(h)
        w.writerow(['scenario','seed','algorithm','query','time_s','source','key','target','found','success','hops','messages','latency_ms'])
        e.writerow(['scenario','seed','time_s','active','chord_maintenance','pingpong_maintenance','chord_state','pingpong_state'])
        ev.writerow(['scenario','seed','time_s','kind','node'])
        for scenario in ['stable','churn','mass']:
            for seed in cfg['seeds']:
                net = Network(cfg, seed)
                workload = np.random.default_rng(seed+100000)
                dynamics = np.random.default_rng(seed+200000)
                maintenance = np.random.default_rng(seed+300000)
                probes = np.random.default_rng(seed+400000)
                times = np.sort(workload.uniform(0, cfg['duration_s'], cfg['queries']))
                keys = workload.integers(0, net.mod, cfg['queries'])
                sources = workload.integers(0, net.n, cfg['queries'])
                next_change = dynamics.exponential(cfg['mean_uptime_s'], net.n)
                mean_down = cfg['mean_uptime_s']*cfg['failure_percent']/(100-cfg['failure_percent'])
                epoch, shock = 0., False
                q = 0
                while epoch < cfg['duration_s']:
                    if scenario == 'churn':
                        for u in np.flatnonzero(next_change <= epoch):
                            net.active[u] = not net.active[u]
                            ev.writerow([scenario,seed,epoch,'join' if net.active[u] else 'leave',int(u)])
                            mean = cfg['mean_uptime_s'] if net.active[u] else mean_down
                            next_change[u] = epoch+dynamics.exponential(mean)
                    if scenario != 'stable' and not shock and epoch >= cfg['duration_s']/2:
                        n = int(np.floor(net.n*cfg['failure_percent']/100+0.5))
                        for u in dynamics.choice(np.flatnonzero(net.active), n, replace=False):
                            net.active[u] = False
                            next_change[u] = float('inf')
                            ev.writerow([scenario,seed,epoch,'mass_leave',int(u)])
                        shock = True
                    # Measure the shock before the first repair cycle. Maintenance
                    # happens at epoch end, so the first post-shock queries see stale state.
                    live = np.flatnonzero(net.active)
                    live_ids = [net.ids[u] for u in live]
                    boundary = epoch+cfg['maintenance_s']
                    while q < len(times) and times[q] < boundary:
                        source = int(sources[q])
                        if not net.active[source]:
                            source = int(live[source % len(live)])
                        key = int(keys[q])
                        target = int(live[bisect.bisect_left(live_ids, key) % len(live)])
                        for alg in ['Chord','Ping-pong']:
                            result = net.lookup(source, key) if alg == 'Chord' else pingpong(net, source, target, probes)
                            found,hops,msgs,latency = result
                            ok = found == target and latency <= cfg['lookup_timeout_ms']
                            w.writerow([scenario,seed,alg,q,round(float(times[q]),6),source,key,target,found,int(ok),hops,msgs,round(min(latency,cfg['lookup_timeout_ms']),6)])
                        q += 1
                    state = net.state()
                    traffic = net.maintain(maintenance)
                    # Baseline keeps static addresses and detects failures on demand;
                    # it has no separate periodic maintenance protocol.
                    pp = 0
                    e.writerow([scenario,seed,epoch,len(live),traffic,pp,state,net.n-1])
                    epoch = boundary
                print(f'{scenario} seed={seed}: {q} paired queries', flush=True)
    (output/'config.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='config.json')
    p.add_argument('--output', default='results')
    a = p.parse_args()
    run(json.loads(Path(a.config).read_text(encoding='utf-8')), Path(a.output))
