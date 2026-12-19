import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from fold_env.training_phase import RunActivityLock, RunPhaseLock, require_latest_checkpoint


class TrainingPhaseTest(unittest.TestCase):
    def test_standalone_diagnostics_and_formal_eval_can_share_but_block_training(self):
        with tempfile.TemporaryDirectory() as run:
            with RunActivityLock(run):
                with RunActivityLock(run), RunPhaseLock(run, 'evaluation'):
                    pass
                with self.assertRaisesRegex(RuntimeError, 'already active'):
                    RunPhaseLock(run, 'training')
            with RunPhaseLock(run, 'training'):
                with self.assertRaisesRegex(RuntimeError, 'already active'):
                    RunActivityLock(run)

    def test_diagnostic_child_prevents_training_until_it_exits(self):
        with tempfile.TemporaryDirectory() as run:
            lock = RunActivityLock(run)
            child = subprocess.Popen([sys.executable, '-c', 'input()'],
                                     stdin=subprocess.PIPE, pass_fds=(lock.fd,))
            try:
                lock.close()
                with self.assertRaisesRegex(RuntimeError, 'already active'):
                    RunPhaseLock(run, 'training')
            finally:
                child.communicate(b'\n', timeout=5)
            with RunPhaseLock(run, 'training'):
                pass

    def test_train_and_eval_are_mutually_exclusive(self):
        with tempfile.TemporaryDirectory() as run:
            for phase in ('training', 'evaluation'):
                with RunPhaseLock(run, phase):
                    with self.assertRaisesRegex(RuntimeError, 'already active'):
                        RunPhaseLock(run, 'evaluation' if phase == 'training' else 'training')
                with RunPhaseLock(run, 'training'):
                    pass

    def test_native_child_keeps_lock_after_parent_closes(self):
        with tempfile.TemporaryDirectory() as run:
            lock = RunPhaseLock(run, 'evaluation')
            child = subprocess.Popen([sys.executable, '-c', 'input()'],
                                     stdin=subprocess.PIPE, pass_fds=(lock.fd,))
            try:
                lock.close()
                with self.assertRaisesRegex(RuntimeError, 'already active'):
                    RunPhaseLock(run, 'training')
            finally:
                child.communicate(b'\n', timeout=5)
            with RunPhaseLock(run, 'training'):
                pass

    def test_only_exact_latest_is_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            latest, frozen = run/'latest.pt', run/'frozen.pt'
            latest.write_bytes(b'weights-and-optimizer-at-89436')
            os.link(latest, frozen)
            identity = require_latest_checkpoint(run, frozen)
            copied = run/'copy.pt'
            copied.write_bytes(latest.read_bytes())
            self.assertEqual(require_latest_checkpoint(run, copied), identity)
            newer = run/'new.pt'
            newer.write_bytes(b'weights-and-optimizer-at-90000')
            newer.replace(latest)
            with self.assertRaisesRegex(RuntimeError, 'differs from latest'):
                require_latest_checkpoint(run, frozen)
            self.assertEqual(frozen.read_bytes(), b'weights-and-optimizer-at-89436')


if __name__ == '__main__':
    unittest.main()
