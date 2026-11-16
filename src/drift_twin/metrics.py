"""Evaluation metrics shared by every detector.

All the numbers the project publishes go through this module, so the rules
are written down here once:

* Cycles are process cycles (one bottle), counted from 0. They are not PLC
  scan cycles.
* A detector reports alarm *events*: the cycle index at which an alarm is
  raised. A latched alarm that stays on counts once.
* In a drift run, the drift starts at ``onset`` and the part is considered
  failed at ``failure`` (first cycle where the physical quantity crosses its
  failure threshold). An alarm counts as a detection only if
  ``onset <= alarm < failure``. An alarm raised at or after the failure is
  useless to the maintenance team, so the run counts as missed.
* Alarms raised before ``onset`` are false alarms. They are reported, but they
  do not count as a detection, even if the detector stays in alarm.
* Detectors are compared at the same false alarm rate, measured on healthy
  runs and expressed per hour of operation, with an exact Poisson interval.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

DEFAULT_CONFIDENCE = 0.95
SECONDS_PER_HOUR = 3600.0


@dataclass(frozen=True)
class DriftRunOutcome:
    """What one detector did on one drift run."""

    onset: int
    failure: int
    detected: bool
    alarm_cycle: int | None
    delay_cycles: int | None
    pre_onset_false_alarms: int

    @property
    def life_cycles(self) -> int:
        """Cycles between the start of the drift and the failure."""
        return self.failure - self.onset

    @property
    def delay_life_fraction(self) -> float | None:
        """Delay as a fraction of the remaining life at onset (0 = immediate)."""
        if self.delay_cycles is None:
            return None
        return self.delay_cycles / self.life_cycles


@dataclass(frozen=True)
class RateEstimate:
    """Event rate per hour with an exact (Garwood) confidence interval."""

    events: int
    hours: float
    rate_per_hour: float
    low_per_hour: float
    high_per_hour: float
    confidence: float


@dataclass(frozen=True)
class ProportionEstimate:
    """Binomial proportion with an exact (Clopper-Pearson) confidence interval."""

    successes: int
    trials: int
    proportion: float
    low: float
    high: float
    confidence: float


@dataclass(frozen=True)
class DelaySummary:
    """Detection performance of one detector over a set of drift runs."""

    detection: ProportionEstimate
    median_delay_cycles: float
    q25_delay_cycles: float
    q75_delay_cycles: float
    median_delay_life_fraction: float
    pre_onset_false_alarms: int


def _check_confidence(confidence: float) -> None:
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")


def _as_alarm_cycles(alarm_cycles: Iterable[int]) -> list[int]:
    cycles = sorted(int(c) for c in alarm_cycles)
    if cycles and cycles[0] < 0:
        raise ValueError(f"alarm cycles must be >= 0, got {cycles[0]}")
    return cycles


def evaluate_drift_run(alarm_cycles: Iterable[int], onset: int, failure: int) -> DriftRunOutcome:
    """Score one drift run.

    ``alarm_cycles`` may be in any order. The first alarm in
    ``[onset, failure)`` is the detection.
    """
    if onset < 0:
        raise ValueError(f"onset must be >= 0, got {onset}")
    if failure <= onset:
        raise ValueError(f"failure ({failure}) must come after onset ({onset})")

    cycles = _as_alarm_cycles(alarm_cycles)
    pre_onset = sum(1 for c in cycles if c < onset)
    detection = next((c for c in cycles if onset <= c < failure), None)

    return DriftRunOutcome(
        onset=onset,
        failure=failure,
        detected=detection is not None,
        alarm_cycle=detection,
        delay_cycles=None if detection is None else detection - onset,
        pre_onset_false_alarms=pre_onset,
    )


def hours_of_operation(n_cycles: int, cycle_period_s: float) -> float:
    """Convert a number of process cycles into hours of operation."""
    if n_cycles < 0:
        raise ValueError(f"n_cycles must be >= 0, got {n_cycles}")
    if cycle_period_s <= 0.0:
        raise ValueError(f"cycle_period_s must be > 0, got {cycle_period_s}")
    return n_cycles * cycle_period_s / SECONDS_PER_HOUR


def poisson_rate(events: int, hours: float, confidence: float = DEFAULT_CONFIDENCE) -> RateEstimate:
    """False alarm rate per hour with the exact Garwood interval.

    The bounds come from the chi-square quantiles:
    low = chi2(alpha/2, 2k) / 2 and high = chi2(1 - alpha/2, 2k + 2) / 2,
    both divided by the observation time. With zero events the lower bound is
    0 and the upper bound is -ln(alpha/2), about 3.69 events at 95 %.
    """
    if events < 0:
        raise ValueError(f"events must be >= 0, got {events}")
    if hours <= 0.0:
        raise ValueError(f"hours must be > 0, got {hours}")
    _check_confidence(confidence)

    alpha = 1.0 - confidence
    low_events = 0.0 if events == 0 else stats.chi2.ppf(alpha / 2.0, 2 * events) / 2.0
    high_events = stats.chi2.ppf(1.0 - alpha / 2.0, 2 * events + 2) / 2.0
    return RateEstimate(
        events=events,
        hours=hours,
        rate_per_hour=events / hours,
        low_per_hour=float(low_events) / hours,
        high_per_hour=float(high_events) / hours,
        confidence=confidence,
    )


def false_alarm_rate(
    alarm_cycles: Iterable[int],
    n_cycles: int,
    cycle_period_s: float,
    confidence: float = DEFAULT_CONFIDENCE,
) -> RateEstimate:
    """False alarm rate of a detector on a healthy run of ``n_cycles`` cycles."""
    cycles = _as_alarm_cycles(alarm_cycles)
    if cycles and cycles[-1] >= n_cycles:
        raise ValueError(f"alarm at cycle {cycles[-1]} is outside a run of {n_cycles} cycles")
    hours = hours_of_operation(n_cycles, cycle_period_s)
    return poisson_rate(len(cycles), hours, confidence)


def clopper_pearson(
    successes: int, trials: int, confidence: float = DEFAULT_CONFIDENCE
) -> ProportionEstimate:
    """Exact binomial interval, used for the detection rate."""
    if trials <= 0:
        raise ValueError(f"trials must be > 0, got {trials}")
    if not 0 <= successes <= trials:
        raise ValueError(f"successes must be in [0, {trials}], got {successes}")
    _check_confidence(confidence)

    alpha = 1.0 - confidence
    low = 0.0 if successes == 0 else stats.beta.ppf(alpha / 2.0, successes, trials - successes + 1)
    high = (
        1.0
        if successes == trials
        else stats.beta.ppf(1.0 - alpha / 2.0, successes + 1, trials - successes)
    )
    return ProportionEstimate(
        successes=successes,
        trials=trials,
        proportion=successes / trials,
        low=float(low),
        high=float(high),
        confidence=confidence,
    )


def summarize_drift_runs(
    outcomes: Sequence[DriftRunOutcome], confidence: float = DEFAULT_CONFIDENCE
) -> DelaySummary:
    """Detection rate and delay statistics over a set of drift runs.

    Delay statistics use the detected runs only (numpy's default linear
    interpolation for the quartiles). They are NaN when nothing was detected,
    which is why the detection rate must always be read first.
    """
    if not outcomes:
        raise ValueError("at least one drift run is needed")

    detected = [o for o in outcomes if o.detected]
    detection = clopper_pearson(len(detected), len(outcomes), confidence)

    if detected:
        delays = np.array([o.delay_cycles for o in detected], dtype=float)
        fractions = np.array([o.delay_life_fraction for o in detected], dtype=float)
        q25, median, q75 = np.percentile(delays, [25.0, 50.0, 75.0])
        median_fraction = float(np.median(fractions))
    else:
        q25 = median = q75 = median_fraction = math.nan

    return DelaySummary(
        detection=detection,
        median_delay_cycles=float(median),
        q25_delay_cycles=float(q25),
        q75_delay_cycles=float(q75),
        median_delay_life_fraction=median_fraction,
        pre_onset_false_alarms=sum(o.pre_onset_false_alarms for o in outcomes),
    )
