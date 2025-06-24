from slither_setup.peak_guide import (
    Benchmark_Engine,
    Recommendation_Engine,
    get_method_registry,
    Peak_Analysis_Engine
)


import numpy as np

fs = 100  # Sampling frequency (Hz)
x = np.linspace(0, 6 * np.pi, 1000)
signal = np.sin(x) + 0.3 * np.random.randn(1000)

methods = get_method_registry()

Benchmark_Engine(
    signal=signal,
    fs=fs,
    start_idx=0,
    end_idx=300,  # or 1000
    methods=methods,
    show_plot=True
)


Peak_Analysis_Engine(
    signal=signal,
    fs=fs,
    signal_type="noisy",  # one of: clean, noisy, motion, low_amplitude, baseline_drift, unstable_periodic
    start_idx=0,
    end_idx=300
)
