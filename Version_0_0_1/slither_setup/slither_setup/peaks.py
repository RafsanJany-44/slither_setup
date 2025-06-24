import numpy as np
from scipy.signal import find_peaks, hilbert, correlate, butter, filtfilt, savgol_filter
from scipy.fft import fft
from scipy.ndimage import gaussian_filter1d
from typing import List
from scipy.signal import medfilt



def ricker(points: int, a: float) -> np.ndarray:
    A = 2 / (np.sqrt(3 * a) * (np.pi ** 0.25))
    wsq = a ** 2
    x = np.linspace(-points // 2, points // 2, points)
    return A * (1 - (x ** 2) / wsq) * np.exp(-(x ** 2) / (2 * wsq))




class DerivativeBased:
    
    @staticmethod
    def differential_zero_crossing(signal: np.ndarray) -> np.ndarray:
        #Reference:A. V. Oppenheim and A. S. Willsky, "Signals and Systems", 2nd Edition, Prentice Hall, 1997.
        diff_signal = np.diff(signal)
        zero_crossings = np.where(np.diff(np.sign(diff_signal)))[0]
        return zero_crossings
    @staticmethod
    def zero_crossing(signal: np.ndarray) -> np.ndarray:
        # Ref: Oppenheim et al., "Signals and Systems"
        return np.where(np.diff(np.sign(signal)))[0]

    @staticmethod
    def second_derivative_zero_crossing(signal: np.ndarray) -> np.ndarray:
        # Ref: Gonzalez & Woods, "Digital Image Processing"
        second_deriv = np.diff(signal, n=2)
        return np.where(np.diff(np.sign(second_deriv)))[0]

    @staticmethod
    def pan_tompkins(signal: np.ndarray, threshold_ratio: float = 0.6, distance: int = 30) -> np.ndarray:
        # Ref: Pan & Tompkins, IEEE T-BME, 1985
        diff = np.diff(signal)
        squared = diff ** 2
        integrated = np.convolve(squared, np.ones(10), mode='same')
        threshold = threshold_ratio * np.max(integrated)
        peaks, _ = find_peaks(integrated, height=threshold, distance=distance)
        return peaks

    @staticmethod
    def squared_derivative(signal: np.ndarray, window: int = 10) -> np.ndarray:
        # Ref: Derivative Squared Integration for QRS detection (variant of Pan-Tompkins)
        squared = np.diff(signal) ** 2
        integrated = np.convolve(squared, np.ones(window), mode='same')
        peaks, _ = find_peaks(integrated, height=np.mean(integrated))
        return peaks


class LocalMaxima:
    @staticmethod
    def scipy_find_peaks(signal: np.ndarray, distance: int = 30, prominence: float = 0.5) -> np.ndarray:
        # Ref: SciPy Documentation, scipy.signal.find_peaks
        peaks, _ = find_peaks(signal, distance=distance, prominence=prominence)
        return peaks

    @staticmethod
    def sliding_window(signal: np.ndarray, window_size: int = 5) -> np.ndarray:
        # Ref: Local maximum window-based search
        peaks = []
        for i in range(window_size, len(signal) - window_size):
            window = signal[i - window_size:i + window_size + 1]
            if signal[i] == max(window):
                peaks.append(i)
        return np.array(peaks)


class EnvelopeBased:
    @staticmethod
    def hilbert_envelope(signal: np.ndarray, distance: int = 30) -> np.ndarray:
        # Ref: Boashash, B. (1992)
        envelope = np.abs(hilbert(signal))
        peaks, _ = find_peaks(envelope, distance=distance)
        return peaks

    @staticmethod
    def moving_average_envelope(signal: np.ndarray, window_size: int = 10, distance: int = 30) -> np.ndarray:
        # Ref: Smoothing with MA used in audio/EMG analysis
        envelope = np.convolve(np.abs(signal), np.ones(window_size)/window_size, mode='same')
        peaks, _ = find_peaks(envelope, distance=distance)
        return peaks


class TransformBased:
    @staticmethod
    def autocorrelation(signal: np.ndarray, fs: float, distance: int = None, prominence: float = 0.1) -> np.ndarray:
        # Ref: Verkruysse et al. (2008), de Haan et al. (2013)
        autocorr = correlate(signal - np.mean(signal), signal - np.mean(signal), mode='full')
        autocorr = autocorr[autocorr.size // 2:]
        if distance is None:
            distance = int(fs * 0.5)
        peaks, _ = find_peaks(autocorr, distance=distance, prominence=np.max(autocorr) * prominence)
        return peaks

    @staticmethod
    def cwt_peaks(signal: np.ndarray, widths: List[int] = list(range(1, 31))) -> np.ndarray:
        """
        CWT Peak Detection using manually defined Ricker wavelet.
        Reference: Du, P., et al. (2006). "Wavelet-based peak detection for mass spectrometry".
        """
        def cwt(signal, widths):
            output = np.zeros((len(widths), len(signal)))
            for idx, width in enumerate(widths):
                wavelet = ricker(len(signal), width)
                conv = np.convolve(signal, wavelet, mode='same')
                output[idx] = conv
            return output

        cwt_matrix = cwt(signal, widths)
        max_cwt = np.max(cwt_matrix, axis=0)
        peaks, _ = find_peaks(max_cwt)
        return peaks


    @staticmethod
    def fft_peaks(signal: np.ndarray, threshold_ratio: float = 0.1) -> np.ndarray:
        # Ref: Frequency domain peak detection, HRV, etc.
        spectrum = np.abs(fft(signal))
        peaks, _ = find_peaks(spectrum, height=np.max(spectrum) * threshold_ratio)
        return peaks


class StatisticalEnergy:
    @staticmethod
    def short_term_energy(signal: np.ndarray, window: int = 10, threshold: float = 0.3) -> np.ndarray:
        # Ref: Widely used in EMG, VAD
        energy = np.convolve(signal**2, np.ones(window), mode='same')
        peaks, _ = find_peaks(energy, height=np.max(energy)*threshold)
        return peaks

    @staticmethod
    def rms_energy(signal: np.ndarray, window: int = 10, threshold: float = 0.3) -> np.ndarray:
        # Ref: RMS Envelope (EMG, muscle activation)
        rms = np.sqrt(np.convolve(signal**2, np.ones(window)/window, mode='same'))
        peaks, _ = find_peaks(rms, height=np.max(rms)*threshold)
        return peaks

    @staticmethod
    def spectral_entropy_gradient(signal: np.ndarray) -> np.ndarray:
        # Ref: Entropy-based edge/peak analysis
        gradient = np.gradient(signal)
        squared = gradient ** 2
        peaks, _ = find_peaks(squared, height=np.mean(squared))
        return peaks


class GradientSSF:
    @staticmethod
    def ssf(signal: np.ndarray, window: int = 5, threshold: float = 0.5, distance: int = 30) -> np.ndarray:
        # Ref: Zong et al. (2003), Slope Sum Function
        ssf = np.zeros_like(signal)
        for i in range(window, len(signal) - window):
            ssf[i] = np.sum(np.abs(np.diff(signal[i - window:i + window])))
        ssf = ssf / np.max(ssf)
        peaks, _ = find_peaks(ssf, height=threshold, distance=distance)
        return peaks

    @staticmethod
    def first_order_diff_histogram(signal: np.ndarray, bins: int = 10) -> np.ndarray:
        # Ref: Peak classification by histogram clustering (heuristic)
        diff = np.diff(signal)
        hist, _ = np.histogram(diff, bins=bins)
        peaks, _ = find_peaks(hist)
        return peaks

    @staticmethod
    def slope_sum_function(signal: np.ndarray, window: int = 10) -> np.ndarray:
        # Ref: Biomedical signal processing variant of SSF
        ssf = np.zeros_like(signal)
        for i in range(window, len(signal)):
            ssf[i] = np.sum(np.diff(signal[i-window:i]))
        peaks, _ = find_peaks(ssf)
        return peaks


class AMPD:
    @staticmethod
    def ampd(signal: np.ndarray, L: int = None) -> np.ndarray:
        # Ref: Scholkmann et al. (2012)
        N = len(signal)
        if L is None:
            L = N // 2 - 1
        LSM = np.ones((L, N))
        for k in range(1, L):
            for i in range(k, N - k):
                if not (signal[i] > signal[i - k] and signal[i] > signal[i + k]):
                    LSM[k, i] = 0
        G = np.sum(LSM, axis=0)
        peaks = np.where(G == np.max(G))[0]
        return peaks

    @staticmethod
    def modified_ampd(signal: np.ndarray, threshold_factor: float = 0.5) -> np.ndarray:
        # Ref: Modified AMPD variant for robustness
        noise_threshold = np.std(signal) * threshold_factor
        diff_signal = np.diff(signal)
        peaks = np.where((np.hstack([0, diff_signal]) > 0) &
                        (np.hstack([diff_signal, 0]) < 0) &
                        (np.abs(signal - np.mean(signal)) > noise_threshold))[0]
        return peaks

    @staticmethod
    def fast_ampd(signal: np.ndarray, window: int = 10) -> np.ndarray:
        # Ref: Scholkmann et al. (2012) - Vectorized AMPD Approximation
        N = len(signal)
        L = window
        peaks = []
        for i in range(L, N - L):
            if all(signal[i] > signal[i - k] and signal[i] > signal[i + k] for k in range(1, L)):
                peaks.append(i)
        return np.array(peaks)

    @staticmethod
    def famd(signal: np.ndarray, scale_limit: int = 100) -> np.ndarray:
        # Ref: Scholkmann et al. (2012) — FAMD approximation
        N = len(signal)
        L = min(scale_limit, N // 2)
        local_maxima = np.zeros(N)
        for k in range(1, L):
            local_maxima[k:N-k] += ((signal[k:N-k] > signal[0:N-2*k]) & (signal[k:N-k] > signal[2*k:N])).astype(int)
        peaks = np.where(local_maxima == np.max(local_maxima))[0]
        return peaks


class Thresholding:
    @staticmethod
    def static_threshold(signal: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        # Ref: Fixed amplitude threshold crossing
        return np.where(signal > threshold)[0]

    @staticmethod
    def adaptive_threshold(signal: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        # Ref: Adaptive threshold based on max amplitude
        threshold = alpha * np.max(signal)
        peaks, _ = find_peaks(signal, height=threshold)
        return peaks

    @staticmethod
    def max_thresholding(signal: np.ndarray, window: int = 10) -> np.ndarray:
        # Ref: Local max over short window used as threshold
        threshold = np.max(signal[:window])
        peaks, _ = find_peaks(signal, height=threshold)
        return peaks


class Filtering:
    @staticmethod
    def bandpass_local_maxima(signal: np.ndarray, fs: float = 100.0, lowcut: float = 0.5, highcut: float = 3.5) -> np.ndarray:
        # Ref: Signal bandpass then peak finding
        nyq = 0.5 * fs
        b, a = butter(2, [lowcut / nyq, highcut / nyq], btype='band')
        filtered = filtfilt(b, a, signal)
        peaks, _ = find_peaks(filtered)
        return peaks

    @staticmethod
    def savgol_peak(signal: np.ndarray, window_length: int = 11, polyorder: int = 3) -> np.ndarray:
        # Ref: Savitzky-Golay smoothing + peak detection
        smoothed = savgol_filter(signal, window_length=window_length, polyorder=polyorder)
        peaks, _ = find_peaks(smoothed)
        return peaks

    @staticmethod
    def morphological_peaks(signal: np.ndarray, size: int = 5) -> np.ndarray:
        # Ref: Morphological dilation filtering
        from scipy.ndimage import grey_dilation
        max_filtered = grey_dilation(signal, size=size)
        peaks = np.where(signal == max_filtered)[0]
        return peaks

    @staticmethod
    def gaussian_smooth_peaks(signal: np.ndarray, sigma: float = 1.0) -> np.ndarray:
        # Ref: Gaussian smoothing + peak detection
        smoothed = gaussian_filter1d(signal, sigma=sigma)
        peaks, _ = find_peaks(smoothed)
        return peaks

    @staticmethod
    def median_filtered_peaks(signal: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        # Ref: Median filter + peak detection
        filtered = medfilt(signal, kernel_size=kernel_size)
        peaks, _ = find_peaks(filtered)
        return peaks
    
    
class ClassicalPeakMethods:
    @staticmethod
    def peak_valley_detector(signal: np.ndarray, min_distance: int = 10) -> np.ndarray:
        
        #Reference:G. D. Clifford, F. Azuaje, and P. E. McSharry, "Advanced Methods and Tools for ECG Data Analysis",
        #Reference:Artech House, 2006. Also inspired by classical peak-valley alternation in biomedical signals.

        peaks, _ = find_peaks(signal, distance=min_distance)
        valleys, _ = find_peaks(-signal, distance=min_distance)

        # Check alternation condition: valley - peak - valley
        valid_peaks = []
        for peak in peaks:
            left_valleys = valleys[valleys < peak]
            right_valleys = valleys[valleys > peak]
            if len(left_valleys) > 0 and len(right_valleys) > 0:
                valid_peaks.append(peak)
        return np.array(valid_peaks)
