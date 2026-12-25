"""Bounded request lifetime independent of ROS and simulation time."""

class RequestDeadline:
    def __init__(self, timeout_s=5.0, max_retries=2):
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.token = 0
        self.active = False
        self.retries = 0

    def begin(self, now, retry=False):
        if not retry:
            self.retries = 0
        self.token += 1
        self.active = True
        self.deadline = now + self.timeout_s
        return self.token

    def finish(self, token):
        if not self.active or token != self.token:
            return False
        self.active = False
        return True

    def poll(self, now):
        if not self.active or now < self.deadline:
            return None
        self.active = False
        self.token += 1
        if self.retries >= self.max_retries:
            return 'exhausted'
        self.retries += 1
        return 'retry'
