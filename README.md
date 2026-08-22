# Leaky Integrate-and-Fire Neuron Simulation

This project implements a small, mechanistic Leaky Integrate-and-Fire (LIF)
neuron in Python. I built it to understand how a continuous membrane-potential
equation becomes an executable numerical model, and how the timestep affects
both spike measurements and runtime.

The project deliberately stays focused: NumPy handles arrays, matplotlib makes
the figures, and pytest checks the model's important behaviour. It is a useful
model of threshold-driven spike *events*, but it is not a detailed model of a
biological action potential.

## What is a LIF neuron?

A cell membrane separates electrical charge. In the LIF abstraction, the
membrane behaves like a capacitor that stores charge, while ion leakage through
the membrane behaves like a resistor. An injected current changes the membrane
potential, and the leak draws it back towards a resting value.

The subthreshold membrane equation used here is

```text
tau_m dV/dt = -(V - V_rest) + R_m I(t)
```

where:

- `V` is membrane potential in millivolts (mV);
- `V_rest` is resting potential in mV;
- `I(t)` is injected current in nanoamps (nA);
- `R_m` is membrane resistance in megaohms (MOhm); and
- `tau_m = R_m C_m` is the membrane time constant in milliseconds (ms),
  with capacitance `C_m` in nanofarads (nF).

These units fit together directly: MOhm times nA gives mV, and MOhm times nF
gives ms. The default `R_m = 100 MOhm` and `C_m = 0.2 nF` therefore give
`tau_m = 20 ms`.

For a constant current, the passive equilibrium is

```text
V_infinity = V_rest + R_m I.
```

This relationship makes the input choices interpretable. The default
subthreshold current of 0.10 nA approaches -55 mV, below the -50 mV threshold.
The 0.25 nA current has a passive equilibrium of -40 mV, so it reaches threshold
and generates repeated events.

## Forward Euler discretisation

First, divide the differential equation by the time constant:

```text
dV/dt = (-(V - V_rest) + R_m I(t)) / tau_m.
```

Forward Euler approximates the derivative using the current state and advances
the solution by one timestep `dt`:

```text
(V(t + dt) - V(t)) / dt ~= (-(V(t) - V_rest) + R_m I(t)) / tau_m
```

Rearranging gives the update implemented in
[`src/lif_neuron.py`](src/lif_neuron.py):

```text
V(t + dt) = V(t) + dt * (-(V(t) - V_rest) + R_m I(t)) / tau_m.
```

The current is sampled at the left-hand end of each interval, as expected for
Forward Euler. Simulation arrays include both `t = 0` and the requested end
time, so a 10 ms run with `dt = 0.5 ms` contains 21 samples and 20 updates.

## Threshold, reset, and refractory dynamics

The differential equation describes only subthreshold voltage. I add three
event rules to represent spiking:

1. If an Euler update reaches or exceeds threshold, record a spike at the end
   of that interval.
2. Store the reset potential instead of an artificial action-potential shape.
3. Clamp voltage at reset during the absolute refractory period. Integration
   and threshold detection resume afterwards.

Plots show each spike as a marker at threshold even though the stored voltage
sample is already reset. This makes the event visible without pretending that
the model calculates the rapid ionic waveform of a real action potential.

## Experiments

Run the standard stimulation experiments with:

```bash
python scripts/run_simulation.py
```

They use `dt = 0.1 ms` and three currents:

- **Constant subthreshold (0.10 nA):** voltage approaches -55 mV and does not
  spike.
- **Constant suprathreshold (0.25 nA):** the neuron repeatedly reaches
  threshold, resets, and fires 9 times in 200 ms.
- **Piecewise current:** a subthreshold pulse, a suprathreshold pulse, and a
  shorter intermediate pulse demonstrate time-dependent responses (3 spikes).

![Piecewise-current response](figures/time_varying.png)

The other stimulation figures are
[`figures/subthreshold.png`](figures/subthreshold.png) and
[`figures/suprathreshold.png`](figures/suprathreshold.png).

## Why timestep selection matters

Forward Euler replaces continuous evolution with finite jumps. A coarse step
can move past threshold and timestamp a crossing late. Repeated small timing
errors can accumulate across reset-and-refractory cycles and can even change
the spike count.

For the passive (no-event) LIF equation, Euler's usual linear stability bound is
`0 < dt < 2 tau_m`. Passing that bound does not guarantee accurate spike times:
thresholding and reset introduce discontinuities, and these require finer time
resolution than passive stability alone suggests.

Run the sensitivity experiment with:

```bash
python scripts/timestep_analysis.py
```

It runs the same 200 ms, 0.25 nA experiment at 1.0, 0.5, 0.1, 0.05, and
0.01 ms. The 0.01 ms solution is used as a **numerical reference**, not as an
exact analytical solution. Voltage at reference-grid points is interpolated
onto each coarser grid before calculating RMSE. Spikes are paired in time order
to measure timing error. Voltage RMSE includes reset discontinuities, so timing
shifts around a reset contribute strongly to it.

| dt (ms) | Updates | Spikes | Count difference | Voltage RMSE (mV) | Mean spike-time error (ms) |
|---:|---:|---:|---:|---:|---:|
| 1.00 | 200 | 10 | +1 | 4.8380 | 1.6500 |
| 0.50 | 400 | 9 | 0 | 2.6508 | 0.8500 |
| 0.10 | 2,000 | 9 | 0 | 1.4245 | 0.1500 |
| 0.05 | 4,000 | 9 | 0 | 0.8900 | 0.1000 |
| 0.01 | 20,000 | 9 | 0 | 0.0000 | 0.0000 |

On the development machine, typical median runtimes ranged from about 0.13 ms
at `dt = 1 ms` to 11 ms at `dt = 0.01 ms`. Runtime depends on hardware and
background activity, so the script measures it again on every run.

![Timestep trajectories and spikes](figures/timestep_comparison.png)

![Accuracy and cost comparison](figures/timestep_accuracy_cost.png)

The results support using `dt = 0.1 ms` for these demonstrations: it preserves
the reference spike count, keeps mean matched-spike error to 0.15 ms, and is
much cheaper than 0.01 ms. The decreasing differences at the tested steps are
evidence of timestep sensitivity, but this limited experiment is not presented
as a formal convergence proof.

## Installation and reproducibility

Python 3.10 or newer is recommended. From the repository root:

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

or on macOS/Linux:

```bash
source .venv/bin/activate
```

Then install, run, and test:

```bash
python -m pip install -r requirements.txt
python scripts/run_simulation.py
python scripts/timestep_analysis.py
python -m pytest -q
```

Both scripts use a non-interactive matplotlib backend and save reproducible PNG
files under `figures/`. Runtime values are the only machine-dependent output.

## Project structure

```text
.
├── README.md
├── requirements.txt
├── src/
│   ├── lif_neuron.py      # parameters, result type, Euler simulation
│   ├── currents.py        # constant, pulse, and piecewise inputs
│   ├── experiments.py     # reproducible stimulation conditions
│   ├── timestep.py        # sensitivity metrics and timing
│   └── plotting.py        # matplotlib visualisations
├── scripts/
│   ├── run_simulation.py
│   └── timestep_analysis.py
├── tests/
│   └── test_lif_neuron.py
└── figures/               # generated example results
```

## Assumptions and limitations

The LIF model is useful because it connects passive membrane charging to spike
timing with few parameters. Its outputs can be called biologically plausible
spike behaviour in the limited sense that sufficient input produces separated
threshold events with reset and an absolute refractory period.

It does **not** include voltage-gated ion channels, action-potential shape,
spatial dendrites, synaptic conductances, adaptation, stochastic channel noise,
or the diversity of real neurons. The reset is a modelling rule rather than a
simulated repolarisation mechanism. Parameters are reasonable for a simplified
demonstration, but they are not fitted to a particular cortical cell or dataset.

These boundaries matter: this project demonstrates numerical translation of a
first-order membrane equation and defensible timestep selection, not detailed
cortical physiology or a biophysical Hodgkin-Huxley-type neuron.

