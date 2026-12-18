"""Offline regression tests for the launcher and pipeline log checks."""
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
check = runpy.run_path(str(ROOT / 'check-pipeline.py'))['check']
OK = [
    'R22W 0 1280 32768 7208960 blk.0.attn_q_b.weight',
    'I run: WRENPIPE ok ubatches=11 slots=4 stages=4 wall_ms=100',
    'I PVC41: restored 4893 evaluated tokens',
    'I hit_gate: R22 persistent tail tokens=4',
    'I PVC41: restored 5406 evaluated tokens',
    'I hit_gate: R22 persistent tail tokens=2',
]


class Pipeline(unittest.TestCase):
    def test_success(self):
        self.assertEqual(check(OK)['observed_tail_sizes'], {'4': 1, '2': 1})

    def test_repeated_replica(self):
        with self.assertRaisesRegex(ValueError, 'Repeated'):
            check(OK + OK[:1])

    def test_gpu_error(self):
        with self.assertRaisesRegex(ValueError, 'GPU'):
            check(OK + ['CUDA error: out of memory'])

    def test_no_coverage(self):
        for missing in range(len(OK)):
            with self.assertRaisesRegex(ValueError, 'Insufficient'):
                check(OK[:missing] + OK[missing + 1:])

    def test_launcher(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stub = root / 'server'
            stub.write_text('#!/bin/bash\n'
                            'echo "${WREN_PREFILL_PIPE_SLOTS:-off} ${WREN_MOE_CEILINGS_MIB:-off}"\n'
                            'echo "$@"\n')
            stub.chmod(0o700)
            # Only the stub is executed. Nonempty placeholder files stand in for weights.
            cmd = ['bash', ROOT / 'serve-m40.sh', stub, stub, stub]
            env = {'PATH': os.defpath}
            base = subprocess.check_output(cmd + [root], env=env, text=True).splitlines()
            env['WREN_PREFILL_PIPE'] = '1'
            tuned = subprocess.check_output(cmd + [root], env=env, text=True).splitlines()
            self.assertEqual(base[0], 'off off')
            self.assertEqual(tuned[0], '4 12032,14336,8832,14976')
            self.assertEqual(base[1], tuned[1])
            self.assertIn('--spec-draft-device CUDA2', tuned[1])
            self.assertIn('--moe-cache-mib 52224', tuned[1])
            self.assertEqual(subprocess.run(cmd, env=env, capture_output=True).returncode, 2)


if __name__ == '__main__':
    unittest.main()
