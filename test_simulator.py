import json
import unittest
from pathlib import Path
import numpy as np
from simulator import Network, pingpong


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(Path('config.json').read_text(encoding='utf-8'))
        self.cfg.update(nodes=32, bits=8, successors=8, lookup_timeout_ms=100000)
        self.net = Network(self.cfg, 42)

    def test_all_keys_all_sources_stable(self):
        for source in range(32):
            for key in range(256):
                found, _, _, _ = self.net.lookup(source, key)
                self.assertEqual(found, self.net.initial_owner(key))

    def test_failure_and_rejoin_convergence(self):
        self.net.active[[3,4,5]] = False
        rng = np.random.default_rng(77)
        for _ in range(30):
            self.net.maintain(rng)
        self.assert_all_live_keys()
        self.net.active[:] = True
        for _ in range(40):
            self.net.maintain(rng)
        self.assert_all_live_keys()

    def assert_all_live_keys(self):
        live = np.flatnonzero(self.net.active)
        for source in live:
            for key in range(256):
                target = min(live, key=lambda u: (self.net.ids[u]-key) % 256)
                self.assertEqual(self.net.lookup(source,key)[0], target)

    def test_pingpong_and_deadline(self):
        rng = np.random.default_rng(5)
        for target in range(32):
            found,hops,messages,latency = pingpong(self.net,0,target,rng)
            self.assertEqual(found,target)
            self.assertEqual(messages, hops+int(target != 0))
        self.net.cfg['lookup_timeout_ms'] = .01
        self.assertEqual(pingpong(self.net,0,31,rng)[0], -1)


if __name__ == '__main__':
    unittest.main()
