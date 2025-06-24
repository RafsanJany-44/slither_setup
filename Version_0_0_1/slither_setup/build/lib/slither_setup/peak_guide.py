import numpy as np
import time
import matplotlib.pyplot as plt
from typing import Callable, Dict, Tuple, List

from .peaks import (
    DerivativeBased, LocalMaxima, EnvelopeBased,
    TransformBased, StatisticalEnergy, GradientSSF, AMPD,
    Thresholding, Filtering, ClassicalPeakMethods
)

def Benchmark_Engine(
    signal: np.ndarray,
    fs: float,
    start_idx: int = 0,
    end_idx: int = 300,
    methods: Dict[str, Callable] = None,
    method_params: Dict[str, dict] = None,
    show_plot: bool = True
) -> List[Tuple[str, int, float]]:
    if methods is None:
        raise ValueError("No methods provided")

    if method_params is None:
        method_params = {}

    segment = signal[start_idx:end_idx]
    results = []

    plt.figure(figsize=(16, 5))
    plt.plot(segment, color='gray', label='Signal')

    colors = plt.cm.get_cmap('tab10', len(methods))

    for idx, (name, method) in enumerate(methods.items()):
        params = method_params.get(name, {})
        try:
            start = time.time()
            if 'fs' in method.__code__.co_varnames:
                peaks = method(segment, fs=fs, **params)
            else:
                peaks = method(segment, **params)
            duration = time.time() - start
            results.append((name, len(peaks), duration))
            plt.plot(peaks, segment[peaks], 'o', label=f"{name} ({len(peaks)}, {duration:.3f}s)", color=colors(idx))
        except Exception as e:
            results.append((name, 0, -1))
            print(f"{name} failed: {e}")

    if show_plot:
        plt.title(f"Peak Detection Benchmark on Signal[{start_idx}:{end_idx}]")
        plt.xlabel("Sample Index")
        plt.ylabel("Amplitude")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    return sorted(results, key=lambda x: x[2] if x[2] >= 0 else float('inf'))

def Recommendation_Engine(signal_type: str) -> List[str]:
    mapping: Dict[str, List[str]] = {
        "clean": [
            "scipy_find_peaks", "ampd", "pan_tompkins",
            "hilbert_envelope", "short_term_energy"
        ],
        "noisy": [
            "modified_ampd", "adaptive_threshold", "cwt_peaks",
            "ssf", "rms_energy"
        ],
        "motion": [
            "cwt_peaks", "hilbert_envelope", "slope_sum_function",
            "ampd", "moving_average_envelope"
        ],
        "low_amplitude": [
            "famd", "autocorrelation", "rms_energy",
            "adaptive_threshold", "savgol_peak"
        ],
        "baseline_drift": [
            "fft_peaks", "hilbert_envelope", "moving_average_envelope",
            "bandpass_local_maxima"
        ],
        "unstable_periodic": [
            "autocorrelation", "ampd", "slope_sum_function",
            "modified_ampd", "zero_crossing"
        ]
    }
    signal_type = signal_type.strip().lower()
    if signal_type not in mapping:
        raise ValueError(f"Unsupported signal type: {signal_type}")
    return mapping[signal_type]

def get_method_registry() -> dict:
    return {
        # Derivative-Based
        "zero_crossing": DerivativeBased.zero_crossing,
        "second_derivative_zero_crossing": DerivativeBased.second_derivative_zero_crossing,
        "pan_tompkins": DerivativeBased.pan_tompkins,
        "squared_derivative": DerivativeBased.squared_derivative,
        "differential_zero_crossing": DerivativeBased.differential_zero_crossing,

        # Local Maxima
        "scipy_find_peaks": LocalMaxima.scipy_find_peaks,
        "sliding_window": LocalMaxima.sliding_window,

        # Envelope-Based
        "hilbert_envelope": EnvelopeBased.hilbert_envelope,
        "moving_average_envelope": EnvelopeBased.moving_average_envelope,

        # Transform-Based
        "autocorrelation": TransformBased.autocorrelation,
        "cwt_peaks": TransformBased.cwt_peaks,
        "fft_peaks": TransformBased.fft_peaks,

        # Statistical & Energy-Based
        "short_term_energy": StatisticalEnergy.short_term_energy,
        "rms_energy": StatisticalEnergy.rms_energy,
        "spectral_entropy_gradient": StatisticalEnergy.spectral_entropy_gradient,

        # Gradient & SSF
        "ssf": GradientSSF.ssf,
        "first_order_diff_histogram": GradientSSF.first_order_diff_histogram,
        "slope_sum_function": GradientSSF.slope_sum_function,

        # AMPD Family
        "ampd": AMPD.ampd,
        "modified_ampd": AMPD.modified_ampd,
        "fast_ampd": AMPD.fast_ampd,
        "famd": AMPD.famd,

        # Thresholding
        "static_threshold": Thresholding.static_threshold,
        "adaptive_threshold": Thresholding.adaptive_threshold,
        "max_thresholding": Thresholding.max_thresholding,

        # Filtering-Based
        "bandpass_local_maxima": Filtering.bandpass_local_maxima,
        "savgol_peak": Filtering.savgol_peak,
        "morphological_peaks": Filtering.morphological_peaks,
        "gaussian_smooth_peaks": Filtering.gaussian_smooth_peaks,
        "median_filtered_peaks": Filtering.median_filtered_peaks,

        # Classical Peak-Based
        "peak_valley_detector": ClassicalPeakMethods.peak_valley_detector,
    }

def Peak_Analysis_Engine(signal: np.ndarray, fs: float, signal_type: str, start_idx: int = 0, end_idx: int = 300):
    methods_to_use = Recommendation_Engine(signal_type)
    registry = get_method_registry()
    selected_methods = {name: registry[name] for name in methods_to_use if name in registry}

    if not selected_methods:
        raise ValueError("No valid methods found for the given signal type")

    results = Benchmark_Engine(
        signal=signal,
        fs=fs,
        start_idx=start_idx,
        end_idx=end_idx,
        methods=selected_methods,
        show_plot=True
    )

    for name, count, runtime in results:
        print(f"{name:25s} | Peaks: {count:3d} | Time: {runtime:.4f} sec")
