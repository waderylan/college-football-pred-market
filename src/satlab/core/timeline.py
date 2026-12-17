"""Virtual-clock dispatcher shared by replay consumers."""

from copy import deepcopy
from dataclasses import dataclass, field
from heapq import heappop, heappush

from satlab.core.store import timestamp


@dataclass
class Timeline:
    events: tuple
    reduce: object
    initial: object
    checkpoint_interval: int = 250
    _checkpoints: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        # The committed sequence is a separate visibility fence. Time is the
        # primary order within that prefix, including late arriving revisions.
        self.events = tuple(sorted(deepcopy(self.events), key=self.boundary))
        self._reset()

    @staticmethod
    def boundary(event):
        return timestamp(event["known_at"], "known_at"), event["seq"]

    def _reset(self):
        self.state = deepcopy(self.initial)
        self.position = 0
        self.now = None
        self.timers = []
        self._ordinal = 0
        self._through_seq = None

    def schedule(self, when, payload):
        when = timestamp(when, "timer")
        if self.now is not None and when < self.now:
            raise ValueError("Timer precedes replay clock")
        self._ordinal += 1
        heappush(self.timers, (when, self._ordinal, deepcopy(payload)))

    def _checkpoint(self):
        self._checkpoints[(self._through_seq, self.position)] = deepcopy(
            (self.state, self.now, self.timers, self._ordinal)
        )
        if len(self._checkpoints) > 16:
            self._checkpoints.pop(next(iter(self._checkpoints)))

    def _apply(self, event, when):
        self.now = when
        self.state = self.reduce(self.state, deepcopy(event), self.schedule)

    def _skip_hidden(self):
        while (
            self.position < len(self.events)
            and self._through_seq is not None
            and (self.events[self.position]["seq"] > self._through_seq)
        ):
            self.position += 1

    def step(self, until=None):
        self._skip_hidden()
        event = self.events[self.position] if self.position < len(self.events) else None
        next_time = self.boundary(event)[0] if event else None
        timer_time = self.timers[0][0] if self.timers else None
        fire_timer = timer_time is not None and (
            next_time is None or timer_time < next_time
        )
        when = timer_time if fire_timer else next_time
        if when is None or (until is not None and when > until):
            return False
        if fire_timer:
            _, order, payload = heappop(self.timers)
            self._apply(
                {
                    "kind": "timer",
                    "ordinal": order,
                    "payload": payload,
                    "known_at": when,
                },
                when,
            )
        else:
            self.position += 1
            self._apply(event, when)
            if self.position % self.checkpoint_interval == 0:
                self._checkpoint()
        return True

    def advance_to(self, when):
        when = timestamp(when, "target replay time")
        if self.now is not None and when < self.now:
            raise ValueError("Use seek to rewind")
        while self.step(until=when):
            pass
        self.now = when
        return deepcopy(self.state)

    def seek(self, when, through_seq=None):
        when = timestamp(when, "target replay time")
        compatible = [
            index
            for (seq, index), (_, saved_at, _, _) in self._checkpoints.items()
            if seq == through_seq and saved_at <= when
        ]
        self._reset()
        self._through_seq = through_seq
        if compatible:
            self.position = max(compatible)
            self.state, self.now, self.timers, self._ordinal = deepcopy(
                self._checkpoints[(through_seq, self.position)]
            )
        return self.advance_to(when)


def reduce_revisions(state, event, _schedule=None):
    """Keep the highest visible revision, including withdrawals."""
    key = (event["source"], event["kind"], event["entity_key"])
    previous = state.get(key)
    if previous is None or event["revision"] > previous["revision"]:
        state[key] = event
    return state
