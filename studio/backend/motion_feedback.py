"""Motion evidence for one tabletop segment. The gripper has its own contact logic."""

from __future__ import annotations

from dataclasses import dataclass

# Ignore encoder chatter when measuring movement, never compare these with
# target minus actual. At 20 Hz the real bus samples at least every third write.
_NOISE = 3
_MIN_SAMPLES = 4
# A folded elbow can use the first 35–56 ticks just to take up gravity
# preload. Count only motion commands with enough travel to probe response.
# No requirement is imposed on the fraction of that travel ultimately reached.
_PRELOAD_TRAVEL = 56
_RELAXED_MIN_SAMPLES = 8
_RELAXED_PRELOAD_TRAVEL = 120


class MotionStallError(RuntimeError):
    """Sustained physical joint stall/jam protection; never downgrade to visual warning."""


@dataclass
class _Axis:
    command: int
    actual: int
    direction: int = 0
    travel: int = 0
    samples: int = 0
    drift_samples: int = 0
    last_read: int | None = None

    def stalled(
        self, command: int, actual: int, final: bool,
        *, preload_travel: int = _PRELOAD_TRAVEL, min_samples: int = _MIN_SAMPLES,
    ) -> bool:
        """Require sustained command travel without corresponding physical progress."""
        change = command - self.command
        self.command = command
        # With a stationary setpoint, watch only a continuous trend *away*
        # from it. A static offset or a single gravity shift is not a trend.
        last = self.actual if self.last_read is None else self.last_read
        self.last_read = actual
        if not change and abs(actual - command) - abs(last - command) > _NOISE:
            self.drift_samples += 1
        else:
            self.drift_samples = 0
        new_direction = False
        if change:
            sign = 1 if change > 0 else -1
            if self.direction != sign:
                new_direction = True
                self.direction = sign
                self.samples = self.travel = 0
            self.travel += abs(change)
            self.samples += 1
        progress = (actual - self.actual) * self.direction
        if self.direction == 0 or progress > _NOISE:
            self.actual = actual
            self.travel = self.samples = 0
            return False
        if new_direction and progress < -_NOISE:
            # An initial shift under load is a new baseline. Subsequent motion
            # must progress in the commanded direction, even if it starts behind.
            self.actual = actual
        # A settled read can confirm a trend, never create one by itself.
        observations = self.samples + int(final and not change)
        return self.travel > preload_travel and observations >= min_samples


class MotionFeedback:
    """Use independent progress histories so one stuck joint cannot hide behind another."""

    def __init__(self, step: str, start: list[int], *, relaxed: bool = False) -> None:
        self.step = step
        self.relaxed = relaxed
        self.axes = [_Axis(q, q) for q in start[:5]]
        self.peak = [0] * 5
        self.warnings: list[str] = []

    def sample(self, target: list[int], actual: list[int], *, final: bool = False) -> None:
        """Accept a fresh, validated read. Never infer contact from an arm axis."""
        preload = _RELAXED_PRELOAD_TRAVEL if self.relaxed else _PRELOAD_TRAVEL
        min_samples = _RELAXED_MIN_SAMPLES if self.relaxed else _MIN_SAMPLES
        for i, axis in enumerate(self.axes):
            self.peak[i] = max(self.peak[i], abs(actual[i] - target[i]))
            stalled = axis.stalled(target[i], actual[i], final, preload_travel=preload, min_samples=min_samples)
            if axis.drift_samples >= _MIN_SAMPLES:
                if self.relaxed:
                    msg = f"{self.step} · J{i + 1} 静止期间存在轻微偏移，已忽略并继续"
                    if msg not in self.warnings:
                        self.warnings.append(msg)
                else:
                    raise RuntimeError(f"{self.step} · J{i + 1} 未收到新目标却持续偏移，已停止。")
            if stalled:
                raise MotionStallError(f"{self.step} · J{i + 1} 持续收到运动指令但无有效进展，可能卡住，已停止。")

    def report(self, target: list[int], actual: list[int]) -> dict:
        """Keep tracking deviations available for diagnostics, including static offsets."""
        data = {
            "step": self.step,
            "target": list(target),
            "actual": list(actual),
            "error_ticks": [a - t for a, t in zip(actual, target, strict=True)],
            "peak_arm_error_ticks": [
                max(peak, abs(a - t)) for peak, a, t in zip(self.peak, actual[:5], target[:5], strict=True)
            ],
        }
        if self.warnings:
            data["warnings"] = list(self.warnings)
        return data
