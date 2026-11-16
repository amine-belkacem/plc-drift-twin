# Specification

Written on 2026-11-16, before any data was generated or any detector was
trained. If a criterion changes later, the change is a separate commit with
the reason, and the original line stays visible in the history.

## Goal

Detect a slow drift of the bottling line before the part fails, name the
drifting part and estimate the remaining cycles, on the Raspberry Pi 5 next to
OpenPLC, without a measurable effect on the PLC scan jitter.

Safety rule: the detection layer never drives an actuator. It writes alarms
and diagnostics read by the SCADA, and a crash of the detector must leave the
process untouched.

## What the twin is allowed to see

Only what the PLC sees: Modbus inputs and outputs, timers and values computed
in Structured Text. Never the internal state of the simulator. Times are
measured by the PLC at the scan period T = 10 ms, so a measured duration
carries a quantisation noise of T / sqrt(12), about 2.9 ms.

## Features computed once per process cycle (one bottle)

| ID | Feature | Mainly sensitive to |
|---|---|---|
| F1 | Conveyor transfer time (entry sensor to filling station sensor) | Conveyor friction |
| F2 | Cylinder stroke time (command to end-of-stroke switch) | Cylinder wear |
| F3 | Filling time (valve open to level set point) | Valve flow, sensor offset |
| F4 | Level slope during filling | Valve flow |
| F5 | Filling sensor minus check-station sensor | Sensor fouling |
| F6 | Level standard deviation during the steady phase | Sensor noise |

F5 relies on two independent level measurements. It is what separates "the
valve delivers less" from "the sensor is lying".

## Injected drifts

| Drift | Physical parameter | Failure threshold |
|---|---|---|
| Cylinder wear | Viscous friction, increasing | Stroke time > 1.5 x nominal |
| Conveyor friction | Load torque, increasing | Transfer time > 1.4 x nominal |
| Valve flow loss | Flow coefficient Cv, decreasing | Filling time > 1.5 x nominal |
| Level sensor fouling | Offset and noise, increasing | Volume error > recipe tolerance |

Linear and exponential shapes, fast (about 2 000 cycles from onset to
failure) and slow (about 20 000 cycles), onset drawn at random and logged.
Normal disturbances that must not trigger an alarm: slow supply pressure
fluctuation (common cause on the cylinder and the valve), recipe change, line
stop and restart.

## Evaluation rules

- Each detector is calibrated to 1 false alarm per hour on healthy set A, and
  that rate is checked on healthy set B (different seeds).
- False alarm rate: at least 500 h of simulated healthy operation, exact
  Poisson (Garwood) 95 % interval.
- Detection delay = alarm cycle - onset cycle. An alarm at or after the
  failure cycle is a miss. Median and interquartile range over at least
  30 seeds x 4 drifts x 2 speeds. Detection rate with a Clopper-Pearson
  interval.
- Diagnosis: one of the four parts or "unknown", confusion matrix.
- Remaining useful life: relative error at 50 % of the life, with an interval.
- Sets A, B and C use disjoint seeds, checked by a test.
- Every detector is run twice, on raw features and on twin residuals. Both
  results are published, whichever wins.

## Success criteria

| ID | Criterion |
|---|---|
| C1 | Measured false alarm rate on set B within [0.5, 2] per hour for every detector |
| C2 | At least one method detects >= 95 % of the drifts before failure, with a median delay <= 20 % of the life |
| C3 | Diagnosis correct for >= 90 % of the detected drifts |
| C4 | Median relative error on the remaining useful life <= 25 % at half-life |
| C5 | On the Pi with all detectors running: added CPU <= 5 % of one core on average, inference latency p99 <= 10 ms, memory <= 300 MB |
| C6 | Scan jitter: the maximum with detectors stays within the reproducibility band of three reference runs, and under the softplc-pi5-determinism criterion (<= 10 % of T, i.e. 1 ms) |
| C7 | One command regenerates every dataset, model and figure from the seeds |
| C8 | The detection layer has no write access to process outputs, checked by a test on the OPC UA permissions |

The numeric band of C6 will be frozen, and dated in this file, after the
reference jitter runs and before the first run with detectors.

If the autoencoder loses to CUSUM, that is a result and it will be reported
as such.
