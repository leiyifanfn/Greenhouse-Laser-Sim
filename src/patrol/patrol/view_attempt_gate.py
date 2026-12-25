"""Per-viewpoint failed-attempt gate, independent of ROS and planning."""

def select_diagnostic_views(views, limit=None, start=0, simulation=False):
    if type(start) is not int or start < 0:
        raise ValueError('diagnostic view start must be a nonnegative integer')
    if start and not simulation:
        raise ValueError('nonzero diagnostic view start requires simulation')
    if limit is None:
        if start:
            raise ValueError('diagnostic view start requires an explicit limit')
        return views
    if type(limit) is not int or limit < 1 or start + limit > len(views):
        raise ValueError('diagnostic views must be within the original spiral')
    return views[start:start+limit]

class ViewAttemptGate:
    """Block a failed target until a completed patrol viewpoint changes."""

    def __init__(self, enabled=False):
        self.enabled = bool(enabled)
        self._view_key = None
        self._failed_pids = set()

    def advance(self, view_key):
        """Advance after a patrol move completes; clear failures on a new view."""
        if not self.enabled or view_key == self._view_key:
            return False
        self._view_key = view_key
        self._failed_pids.clear()
        return True

    def eligible(self, pid):
        """Return whether ``pid`` may be tried at the current viewpoint."""
        return not self.enabled or pid not in self._failed_pids

    def failed(self, pid):
        """Record a failed attempt and report whether it was newly recorded."""
        if not self.enabled or pid in self._failed_pids:
            return False
        self._failed_pids.add(pid)
        return True

    def clear(self, pid):
        """Remove a target's failure record, for example after a confirmed kill."""
        if not self.enabled or pid not in self._failed_pids:
            return False
        self._failed_pids.remove(pid)
        return True
