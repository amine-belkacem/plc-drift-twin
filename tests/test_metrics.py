"""Tests for drift_twin.metrics.

Every expected value is worked out by hand in the comment next to it, so a
reader can check the test without trusting scipy.
"""

import math

import pytest
from scipy import stats

from drift_twin.metrics import (
    DriftRunOutcome,
    clopper_pearson,
    evaluate_drift_run,
    false_alarm_rate,
    hours_of_operation,
    poisson_rate,
    summarize_drift_runs,
)

# Garwood upper bound for zero events at 95 %: the chi-square with 2 degrees
# of freedom is an exponential, so chi2.ppf(0.975, 2) / 2 = -ln(0.025) = ln(40).
GARWOOD_HIGH_K0_EVENTS = 3.688879


def check(got, expected, what, rel=1e-6, abs_=1e-9):
    assert got == pytest.approx(expected, rel=rel, abs=abs_), (
        f"ECHEC {what}: obtenu {got!r}, attendu {expected!r}"
    )


def check_equal(got, expected, what):
    assert got == expected, f"ECHEC {what}: obtenu {got!r}, attendu {expected!r}"


# --- evaluate_drift_run -------------------------------------------------------


def test_first_alarm_inside_the_window_is_the_detection():
    # Alarms at 5 (before onset), 120 and 130. Onset 100, failure 200.
    # Detection = 120, delay = 120 - 100 = 20, life = 100, fraction = 0.2.
    out = evaluate_drift_run([5, 120, 130], onset=100, failure=200)
    check_equal(out.detected, True, "detected")
    check_equal(out.alarm_cycle, 120, "alarm_cycle")
    check_equal(out.delay_cycles, 20, "delay_cycles")
    check_equal(out.pre_onset_false_alarms, 1, "pre_onset_false_alarms")
    check(out.delay_life_fraction, 0.2, "delay_life_fraction")


def test_alarm_order_does_not_matter():
    out = evaluate_drift_run([130, 5, 120], onset=100, failure=200)
    check_equal(out.alarm_cycle, 120, "alarm_cycle with unsorted input")


def test_alarm_on_the_onset_cycle_has_zero_delay():
    out = evaluate_drift_run([100], onset=100, failure=200)
    check_equal(out.delay_cycles, 0, "delay at onset")


def test_alarm_on_the_failure_cycle_is_a_miss():
    # The window is [onset, failure): cycle 200 is already a failed part.
    out = evaluate_drift_run([200, 250], onset=100, failure=200)
    check_equal(out.detected, False, "detected at failure")
    check_equal(out.delay_cycles, None, "delay when missed")
    check_equal(out.delay_life_fraction, None, "fraction when missed")


def test_alarm_before_onset_only_is_a_false_alarm_not_a_detection():
    out = evaluate_drift_run([50], onset=100, failure=200)
    check_equal(out.detected, False, "detected with pre-onset alarm only")
    check_equal(out.pre_onset_false_alarms, 1, "pre_onset_false_alarms")


def test_no_alarm_at_all():
    out = evaluate_drift_run([], onset=0, failure=10)
    check_equal(out.detected, False, "detected without alarm")
    check_equal(out.pre_onset_false_alarms, 0, "pre_onset_false_alarms")


@pytest.mark.parametrize(
    ("alarms", "onset", "failure"),
    [([], -1, 10), ([], 10, 10), ([], 10, 5), ([-3], 0, 10)],
)
def test_invalid_drift_runs_are_rejected(alarms, onset, failure):
    with pytest.raises(ValueError):
        evaluate_drift_run(alarms, onset=onset, failure=failure)


# --- hours and Poisson rates --------------------------------------------------


def test_hours_of_operation():
    # 900 cycles of 4 s = 3600 s = 1 h.
    check(hours_of_operation(900, 4.0), 1.0, "hours for 900 x 4 s")


def test_garwood_zero_events():
    # 0 events in 500 h: rate 0, low 0, high = ln(40) / 500 = 0.00737776 /h.
    est = poisson_rate(0, 500.0)
    check(est.rate_per_hour, 0.0, "rate")
    check(est.low_per_hour, 0.0, "low")
    check(est.high_per_hour, GARWOOD_HIGH_K0_EVENTS / 500.0, "high", rel=1e-6)


def test_garwood_one_event_matches_closed_forms():
    # k = 1, 1 h. Low: chi2(0.025, 2) / 2 = -ln(0.975) = 0.0253178.
    # High: the x where P(Poisson(x) <= 1) = e^-x (1 + x) = 0.025.
    # Published Garwood table: 5.5716. Check: e^-5.5716 * 6.5716 = 0.02499.
    est = poisson_rate(1, 1.0)
    check(est.low_per_hour, -math.log(0.975), "low k=1")
    check(est.high_per_hour, 5.5716, "high k=1", rel=1e-4)
    check(math.exp(-5.5716) * (1 + 5.5716), 0.025, "hand check e^-x (1+x)", rel=1e-3)


@pytest.mark.parametrize(("k", "low", "high"), [(2, 0.2422, 7.2247), (10, 4.7954, 18.3904)])
def test_garwood_matches_published_table(k, low, high):
    est = poisson_rate(k, 1.0)
    check(est.low_per_hour, low, f"low k={k}", rel=1e-4)
    check(est.high_per_hour, high, f"high k={k}", rel=1e-4)


@pytest.mark.parametrize("k", [0, 1, 3, 7, 25])
def test_garwood_bounds_have_the_right_tail_probability(k):
    # Definition of the exact interval: P(N <= k | high) = 2.5 % and
    # P(N >= k | low) = 2.5 %, with N ~ Poisson.
    est = poisson_rate(k, 1.0)
    check(stats.poisson.cdf(k, est.high_per_hour), 0.025, f"upper tail k={k}", rel=1e-6)
    if k > 0:
        check(stats.poisson.sf(k - 1, est.low_per_hour), 0.025, f"lower tail k={k}", rel=1e-6)


def test_false_alarm_rate_from_alarm_cycles():
    # 3 alarms over 9000 cycles of 4 s = 10 h, so 0.3 alarm per hour.
    est = false_alarm_rate([10, 4000, 8999], n_cycles=9000, cycle_period_s=4.0)
    check_equal(est.events, 3, "events")
    check(est.hours, 10.0, "hours")
    check(est.rate_per_hour, 0.3, "rate")


@pytest.mark.parametrize(
    ("events", "hours", "confidence"), [(-1, 1.0, 0.95), (1, 0.0, 0.95), (1, 1.0, 1.0)]
)
def test_invalid_rates_are_rejected(events, hours, confidence):
    with pytest.raises(ValueError):
        poisson_rate(events, hours, confidence)


def test_alarm_outside_the_healthy_run_is_rejected():
    with pytest.raises(ValueError):
        false_alarm_rate([9000], n_cycles=9000, cycle_period_s=4.0)


# --- Clopper-Pearson ----------------------------------------------------------


def test_clopper_pearson_all_successes():
    # 30 / 30: low = 0.025^(1/30) = exp(-3.688879 / 30) = exp(-0.1229626)
    # = e^-0.12 * e^-0.0029626 = 0.8869204 * 0.9970418 = 0.884297, high = 1.
    est = clopper_pearson(30, 30)
    check(est.low, 0.884297, "low 30/30", rel=1e-6)
    check(est.high, 1.0, "high 30/30")


def test_clopper_pearson_no_success():
    # 0 / 30: low = 0, high = 1 - 0.884297 = 0.115703.
    est = clopper_pearson(0, 30)
    check(est.low, 0.0, "low 0/30")
    check(est.high, 0.115703, "high 0/30", rel=1e-5)


@pytest.mark.parametrize(("successes", "trials"), [(1, 0), (-1, 5), (6, 5)])
def test_invalid_proportions_are_rejected(successes, trials):
    with pytest.raises(ValueError):
        clopper_pearson(successes, trials)


# --- summary over runs --------------------------------------------------------


def _outcome(delay):
    alarms = [] if delay is None else [100 + delay]
    return evaluate_drift_run(alarms, onset=100, failure=200)


def test_summary_over_runs():
    # Delays 10, 20, 30, 40 and one miss, life = 100 cycles each.
    # Detection 4 / 5 = 0.8. Median of the 4 delays = (20 + 30) / 2 = 25.
    # Linear quartiles: q25 at position 0.25 * 3 = 0.75 -> 10 + 0.75 * 10 = 17.5,
    # q75 at position 2.25 -> 30 + 0.25 * 10 = 32.5. Median fraction 25 / 100.
    runs = [_outcome(d) for d in (10, 20, 30, 40, None)]
    summary = summarize_drift_runs(runs)
    check_equal(summary.detection.successes, 4, "detections")
    check(summary.detection.proportion, 0.8, "detection rate")
    check(summary.median_delay_cycles, 25.0, "median delay")
    check(summary.q25_delay_cycles, 17.5, "q25 delay")
    check(summary.q75_delay_cycles, 32.5, "q75 delay")
    check(summary.median_delay_life_fraction, 0.25, "median life fraction")


def test_summary_with_nothing_detected_gives_nan_delays():
    summary = summarize_drift_runs([_outcome(None), _outcome(None)])
    check(summary.detection.proportion, 0.0, "detection rate")
    assert math.isnan(summary.median_delay_cycles), (
        f"ECHEC median delay: obtenu {summary.median_delay_cycles!r}, attendu nan"
    )


def test_summary_needs_at_least_one_run():
    with pytest.raises(ValueError):
        summarize_drift_runs([])


def test_outcome_is_immutable():
    out = _outcome(10)
    assert isinstance(out, DriftRunOutcome)
    with pytest.raises(AttributeError):
        out.onset = 0  # type: ignore[misc]
