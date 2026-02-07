"""GPU-synchronized timing utilities for profiling inference.

Reference: https://github.com/FMInference/FlexGen/blob/main/flexgen/timer.py
"""

import time
from typing import Callable, Optional


class _Timer:
    """An individual named timer with start/stop tracking.

    Supports GPU synchronization via an optional sync function,
    ensuring accurate timing of GPU operations.
    """

    def __init__(self, name: str):
        self.name = name
        self.started = False
        self.start_time: Optional[float] = None
        self.start_times: list[float] = []
        self.stop_times: list[float] = []
        self.costs: list[float] = []

    def start(self, sync_func: Optional[Callable] = None) -> None:
        """Start the timer.

        Args:
            sync_func: Optional GPU synchronization function (e.g.,
                       torch.cuda.synchronize) called before recording time.

        Raises:
            AssertionError: If the timer is already running.
        """
        assert not self.started, f"timer {self.name} has already been started."
        if sync_func:
            sync_func()

        self.start_time = time.perf_counter()
        self.start_times.append(self.start_time)
        self.started = True

    def stop(self, sync_func: Optional[Callable] = None) -> None:
        """Stop the timer and record elapsed time.

        Args:
            sync_func: Optional GPU synchronization function called
                       before recording the stop time.

        Raises:
            AssertionError: If the timer is not currently running.
        """
        assert self.started, f"timer {self.name} is not started."
        if sync_func:
            sync_func()

        stop_time = time.perf_counter()
        self.costs.append(stop_time - self.start_time)
        self.stop_times.append(stop_time)
        self.started = False

    def reset(self) -> None:
        """Reset all timer state."""
        self.started = False
        self.start_time = None
        self.start_times = []
        self.stop_times = []
        self.costs = []

    def elapsed(self, mode: str = "average") -> float:
        """Calculate the elapsed time.

        Args:
            mode: Aggregation mode — "average" or "sum".

        Returns:
            Elapsed time in seconds.

        Raises:
            RuntimeError: If mode is not "average" or "sum".
        """
        if not self.costs:
            return 0.0
        if mode == "average":
            return sum(self.costs) / len(self.costs)
        elif mode == "sum":
            return sum(self.costs)
        else:
            raise RuntimeError("Supported mode is: average | sum")


class Timers:
    """A registry of named timers.

    Usage:
        timers = Timers()
        timer = timers("my-operation")
        timer.start(sync_func=torch.cuda.synchronize)
        # ... do work ...
        timer.stop(sync_func=torch.cuda.synchronize)
        print(timer.elapsed())
    """

    def __init__(self):
        self.timers: dict[str, _Timer] = {}

    def __call__(self, name: str) -> _Timer:
        if name not in self.timers:
            self.timers[name] = _Timer(name)
        return self.timers[name]

    def __contains__(self, name: str) -> bool:
        return name in self.timers


# Global timer instance
timers = Timers()
