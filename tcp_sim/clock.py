"""Discrete tick clock for the simulator.

The simulated world moves forward in fixed steps ("ticks") of 1 ms.
Nothing else happens in the clock: other components read `now_ms` and do
their own work each tick.
"""

TICK_MS = 1  # length of one tick in milliseconds (decision D2)


class Clock:
    """Keeps the current simulated time in milliseconds.

    Example:
        clock = Clock()
        clock.advance()        # now_ms is 1
        clock.advance(10)      # now_ms is 11
    """

    def __init__(self) -> None:
        self.now_ms = 0  # simulated time, starts at 0 ms

    def advance(self, ticks: int = 1) -> int:
        """Move time forward by `ticks` ticks and return the new time in ms.

        Raises:
            ValueError: if `ticks` is negative (time must never go backwards).
        """
        if ticks < 0:
            raise ValueError(f"ticks must be >= 0, got {ticks}")
        self.now_ms += ticks * TICK_MS
        return self.now_ms
