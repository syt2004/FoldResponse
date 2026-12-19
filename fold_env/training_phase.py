"""Exclusive train/evaluate phases and exact checkpoint lineage checks."""
import fcntl
import hashlib
import json
import os
from pathlib import Path


def checkpoint_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def require_latest_checkpoint(run, checkpoint):
    """Reject stale weights even if their filenames or claimed steps look right."""
    latest, checkpoint = Path(run) / 'latest.pt', Path(checkpoint)
    if not latest.is_file() or not checkpoint.is_file():
        raise RuntimeError('Both latest.pt and the selected checkpoint must exist')
    digest = checkpoint_digest(checkpoint)
    if not os.path.samefile(latest, checkpoint) and checkpoint_digest(latest) != digest:
        raise RuntimeError('Selected checkpoint differs from latest.pt; evaluate and resume the same paused state')
    return digest


class RunActivityLock:
    """Many evaluation workers may coexist; training excludes every worker."""
    def __init__(self, run, training=False):
        path = Path(run) / '.training_activity.lock'
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = path.open('a+')
        mode = fcntl.LOCK_EX if training else fcntl.LOCK_SH
        try:
            fcntl.flock(self.stream, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            self.stream.close()
            raise RuntimeError('Training/evaluation already active for this run') from None

    @property
    def fd(self):
        return self.stream.fileno()

    def close(self):
        self.stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class RunPhaseLock:
    """Kernel lock: stale metadata never blocks recovery after processes exit.

    Evaluators pass this descriptor to native children so stopping only the
    queue cannot let training overlap a still-finishing physical rollout.
    """
    def __init__(self, run, phase):
        self.activity = RunActivityLock(run, training=phase == 'training')
        self.path = Path(run) / '.training_evaluation.lock'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open('a+')
        try:
            fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.stream.seek(0)
            owner = self.stream.read()
            self.stream.close()
            self.activity.close()
            raise RuntimeError('Training/evaluation already active for this run: ' + owner) from None
        self.stream.seek(0)
        self.stream.truncate()
        self.stream.write(json.dumps(dict(phase=phase, pid=os.getpid())) + '\n')
        self.stream.flush()

    @property
    def fd(self):
        return self.stream.fileno()

    @property
    def descriptors(self):
        return (self.fd, self.activity.fd)

    def close(self):
        # Do not LOCK_UN: inherited children must retain the lock until exit.
        self.stream.close()
        self.activity.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
