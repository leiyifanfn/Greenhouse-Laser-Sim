"""Track movement requests that must drain before deleting a model."""

class DeleteBarrier:
    def __init__(self):
        self.pending = set()
        self.inflight = {}
        self.unconfirmed = set()

    def begin(self, pid):
        if pid in self.pending:
            return False
        self.inflight[pid] = self.inflight.get(pid, 0) + 1
        return True

    def stop(self, pid):
        self.pending.add(pid)
        return self.inflight.get(pid, 0) == 0 and pid not in self.unconfirmed

    def finish(self, pid, confirmed=True):
        count = self.inflight.get(pid, 0)
        if count <= 0:
            raise ValueError('unmatched movement completion')
        self.inflight[pid] = count - 1
        if not confirmed:
            self.unconfirmed.add(pid)
        return pid in self.pending and count == 1 and pid not in self.unconfirmed

    def respawn(self, pid):
        if self.inflight.get(pid, 0):
            raise ValueError('respawn with movement still in flight')
        self.pending.discard(pid)
        self.unconfirmed.discard(pid)
