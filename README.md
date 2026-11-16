# plc-drift-twin

**Work in progress (J0: evaluation metrics).**

A slowly drifting line (a cylinder that gets slower, a level sensor that
fouls up) usually keeps producing until the day it stops. I want to catch the
drift before that day, say which part is drifting and roughly how many cycles
are left, and do it on the same Raspberry Pi 5 that runs the soft-PLC without
making its scan cycle any less regular.

The plant is the virtual bottling line of
[softplc-pi5-determinism](https://github.com/amine-belkacem/softplc-pi5-determinism),
driven by OpenPLC Runtime v4. On top of it:

- a digital twin, i.e. a simplified nominal model of each sub-system whose
  parameters are identified on healthy data, never copied from the simulator;
- realistic drifts injected with a known start cycle (cylinder wear, conveyor
  friction, valve flow loss, sensor fouling), plus normal disturbances that
  must not raise an alarm (supply pressure, recipe change, restart);
- four detectors compared **at the same false alarm rate**: a Shewhart chart
  as the baseline, CUSUM, Isolation Forest and a small autoencoder;
- online re-estimation of the twin parameters (recursive least squares) to
  name the drifting part and extrapolate the remaining useful life.

The detection layer only writes alarms and diagnostics for the SCADA. It has
no write access to the process outputs.

No results yet. The success criteria are written down in
[docs/SPEC.md](docs/SPEC.md) before any measurement, and nothing will be shown
here as a result unless it can be regenerated from the seeds and scripts in
this repository.

## Layout

| Path | Content |
|---|---|
| `src/drift_twin/` | Python package (J0: evaluation metrics) |
| `tests/` | pytest suite, expected values worked out by hand in the comments |
| `docs/SPEC.md` | Requirements and success criteria, fixed in advance |
| `results/` | Raw measurement outputs, one folder per milestone |

## Running the tests

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

## License

MIT.
