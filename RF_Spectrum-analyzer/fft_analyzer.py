"""FFT spectrum analysis, windowing, peak detection, and spectrogram calculation."""

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from scipy.signal import get_window, spectrogram

from signal_generator import mw_to_dbm


@dataclass
class PeakInfo:
    """Detected spectral peak."""
    freq_mhz: float
    power_dbm: float


@dataclass
class FFTAnalysisResult:
    """Results of FFT spectrum analysis."""
    freqs_mhz: np.ndarray
    spectrum_dbm: np.ndarray
    freq_resolution_hz: float
    freq_resolution_mhz: float
    noise_floor_dbm: float
    peaks: List[PeakInfo]
    spec_freqs_mhz: np.ndarray
    spec_times_ms: np.ndarray
    spec_power_dbm: np.ndarray


def build_window(window_type: str, n: int) -> np.ndarray:
    """Return a normalized window array of length n."""
    w_name = window_type.lower().strip()
    if w_name == "rect":
        win = np.ones(n, dtype=np.float64)
    elif w_name in ("hann", "hamming", "blackman"):
        win = np.asarray(get_window(w_name, n, fftbins=True), dtype=np.float64)
    else:
        raise ValueError(f"Unsupported window type: {window_type}")
    return win


def compute_fft_spectrum(
    signal_bb: np.ndarray,
    sample_rate_hz: float,
    ref_freq_hz: float,
    fft_points: int,
    window_type: str = "hann",
) -> FFTAnalysisResult:
    """Compute shifted FFT magnitude calibrated to dBm, frequency resolution, noise floor, and peaks."""
    if fft_points < 64:
        raise ValueError("FFT points must be at least 64.")

    n_sig = len(signal_bb)
    n_win = min(n_sig, fft_points)
    win = build_window(window_type, n_win)

    # Coherent amplitude/power correction factor for windowing
    coherent_gain = float(np.sum(win)) / n_win
    if coherent_gain <= 1e-12:
        coherent_gain = 1.0

    windowed = signal_bb[:n_win] * win
    fft_vals = np.fft.fft(windowed, n=fft_points) / (n_win * coherent_gain)
    fft_shifted = np.fft.fftshift(fft_vals)

    # Power per bin in mW (for complex baseband, total power is sum(|X|^2))
    bin_power_mw = (np.abs(fft_shifted) ** 2) * 1e3
    spectrum_dbm = np.array([mw_to_dbm(p) for p in bin_power_mw], dtype=np.float64)

    freq_offsets_hz = np.fft.fftshift(np.fft.fftfreq(fft_points, d=1.0 / sample_rate_hz))
    freqs_mhz = (ref_freq_hz + freq_offsets_hz) / 1e6

    # Frequency resolution: Delta f = Fs / N
    delta_f_hz = float(sample_rate_hz) / float(fft_points)
    delta_f_mhz = delta_f_hz / 1e6

    # Estimate noise floor using lower quartile (25th percentile) of spectrum in dBm
    noise_floor_dbm = float(np.percentile(spectrum_dbm, 25))

    # Local peak detection above noise_floor + margin
    threshold_dbm = noise_floor_dbm + 8.0
    peaks: List[PeakInfo] = []
    min_sep_bins = max(1, int(round(0.25e6 / max(delta_f_hz, 1.0))))
    for idx in range(1, len(spectrum_dbm) - 1):
        val = float(spectrum_dbm[idx])
        if val >= threshold_dbm and val >= spectrum_dbm[idx - 1] and val >= spectrum_dbm[idx + 1]:
            if not peaks or abs(freqs_mhz[idx] - peaks[-1].freq_mhz) * 1e6 >= min_sep_bins * delta_f_hz:
                peaks.append(PeakInfo(freq_mhz=float(freqs_mhz[idx]), power_dbm=val))
            elif val > peaks[-1].power_dbm:
                peaks[-1] = PeakInfo(freq_mhz=float(freqs_mhz[idx]), power_dbm=val)

    # Keep top 8 peaks sorted by power descending
    peaks.sort(key=lambda pk: pk.power_dbm, reverse=True)
    peaks = peaks[:8]

    # Spectrogram computation
    nperseg = min(max(64, fft_points // 16), n_sig)
    noverlap = nperseg // 2
    f_spec, t_spec, sxx = spectrogram(
        signal_bb,
        fs=sample_rate_hz,
        window=build_window(window_type, nperseg),
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=max(nperseg, fft_points // 4),
        return_onesided=False,
        mode="psd",
    )
    f_spec_shift = np.fft.fftshift(f_spec)
    sxx_shift = np.fft.fftshift(sxx, axes=0)
    # Convert PSD to approximate dBm/bin equivalent
    bin_bw_hz = sample_rate_hz / max(nperseg, fft_points // 4)
    spec_power_mw = np.maximum(sxx_shift * bin_bw_hz* 1e3, 1e-30)
    spec_power_dbm = 10.0 * np.log10(spec_power_mw)
    spec_freqs_mhz = (ref_freq_hz + f_spec_shift) / 1e6
    spec_times_ms = t_spec * 1e3

    return FFTAnalysisResult(
        freqs_mhz=freqs_mhz,
        spectrum_dbm=spectrum_dbm,
        freq_resolution_hz=delta_f_hz,
        freq_resolution_mhz=delta_f_mhz,
        noise_floor_dbm=noise_floor_dbm,
        peaks=peaks,
        spec_freqs_mhz=spec_freqs_mhz,
        spec_times_ms=spec_times_ms,
        spec_power_dbm=spec_power_dbm,
    )