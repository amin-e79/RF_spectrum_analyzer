"""Complex baseband RF signal and noise synthesis module."""

from dataclasses import dataclass
from typing import Dict
import numpy as np

from config import SimulationConfig, IMPEDANCE_OHMS


def dbm_to_mw(power_dbm: float) -> float:
    """Convert power in dBm to milliwatts (mW)."""
    return float(10.0 ** (power_dbm / 10.0))


def dbm_to_watts(power_dbm: float) -> float:
    """Convert power in dBm to watts (W)."""
    return float(1e-3 * (10.0 ** (power_dbm / 10.0)))


def mw_to_dbm(power_mw: float) -> float:
    """Convert power in milliwatts (mW) to dBm safely."""
    safe_mw = max(float(power_mw), 1e-30)
    return float(10.0 * np.log10(safe_mw))


def watts_to_dbm(power_watts: float) -> float:
    """Convert power in watts (W) to dBm safely."""
    return mw_to_dbm(float(power_watts) * 1e3)


@dataclass
class GeneratedSignals:
    """Container holding generated complex baseband time-series signals."""
    time_s: np.ndarray
    ch1_bb: np.ndarray
    ch2_bb: np.ndarray
    third_bb: np.ndarray
    noise_bb: np.ndarray
    composite_bb: np.ndarray
    sample_rate_hz: float
    ref_freq_hz: float


class SignalGenerator:
    """Generates complex baseband signals, third signal variants, and controlled noise."""

    def __init__(self, cfg: SimulationConfig) -> None:
        self.cfg = cfg

    def validate_config(self) -> None:
        """Validate physical and numerical bounds of the simulation configuration."""
        c = self.cfg
        if c.sample_rate_mhz <= 0:
            raise ValueError("Sample rate (Fs) must be greater than 0 MHz.")
        if c.num_samples < 64 or c.num_samples > 1_048_576:
            raise ValueError("Number of samples must be between 64 and 1,048,576.")
        if c.fft_points < 64 or c.fft_points > 1_048_576:
            raise ValueError("FFT points must be between 64 and 1,048,576.")
        if c.ch1.bandwidth_mhz <= 0 or c.ch2.bandwidth_mhz <= 0:
            raise ValueError("Primary channel bandwidths must be greater than 0 MHz.")
        if c.ch1.bandwidth_mhz >= c.sample_rate_mhz or c.ch2.bandwidth_mhz >= c.sample_rate_mhz:
            raise ValueError("Primary channel bandwidth must be less than sample rate.")
        if c.third_signal.enabled:
            if c.third_signal.bandwidth_mhz <= 0:
                raise ValueError("Third signal bandwidth must be greater than 0 MHz.")
            if c.third_signal.bandwidth_mhz >= c.sample_rate_mhz:
                raise ValueError("Third signal bandwidth must be less than sample rate.")
        if c.noise.bandwidth_mhz <= 0:
            raise ValueError("Noise bandwidth must be greater than 0 MHz.")
        if not (-200.0 <= c.ch1.power_dbm <= 60.0) or not (-200.0 <= c.ch2.power_dbm <= 60.0):
            raise ValueError("Primary channel power must be within [-200, +60] dBm.")
        if not (-200.0 <= c.third_signal.power_dbm <= 60.0):
            raise ValueError("Third signal power must be within [-200, +60] dBm.")
        if not (-200.0 <= c.noise.power_dbm <= 60.0):
            raise ValueError("Noise power must be within [-200, +60] dBm.")

    def _scale_to_power_watts(self, x: np.ndarray, target_power_watts: float) -> np.ndarray:
        """Scale a complex baseband waveform so its mean power matches target_power_watts."""
        current_power = float(np.mean(np.abs(x) ** 2))
        if current_power <= 1e-30:
            return np.zeros_like(x, dtype=np.complex128)
        scale = np.sqrt(target_power_watts / current_power)
        return x * scale

    def _generate_bandlimited_signal(
        self,
        rng: np.random.Generator,
        t: np.ndarray,
        fs_hz: float,
        center_offset_hz: float,
        bw_hz: float,
        power_dbm: float,
        signal_type: str,
    ) -> np.ndarray:
        """Generate a complex baseband signal centered at center_offset_hz relative to ref_freq."""
        n = len(t)
        p_watts = dbm_to_watts(power_dbm)
        nyquist = fs_hz / 2.0
        half_bw = min(bw_hz / 2.0, 0.45 * fs_hz)

        # Baseband complex AWGN filtered to desired bandwidth
        white = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.0)

        if signal_type == "Single Tone":
            # Complex exponential tone at center_offset_hz
            raw = np.exp(1j * 2.0 * np.pi * center_offset_hz * t)
            return self._scale_to_power_watts(raw, p_watts)

        if signal_type == "Multi-tone":
            offsets = np.array([-0.3, 0.0, 0.3]) * half_bw
            raw = np.zeros(n, dtype=np.complex128)
            for idx, df in enumerate(offsets):
                phase = rng.uniform(0, 2 * np.pi)
                raw += np.exp(1j * (2.0 * np.pi * (center_offset_hz + df) * t + phase))
            return self._scale_to_power_watts(raw, p_watts)

        if signal_type == "Modulated Signal":
            # QPSK-like symbol stream shaped and up-shifted in baseband
            sym_rate = max(bw_hz / 1.25, fs_hz / n * 4.0)
            samples_per_sym = max(1, int(round(fs_hz / sym_rate)))
            num_syms = int(np.ceil(n / samples_per_sym)) + 2
            bits_i = rng.choice([-1.0, 1.0], size=num_syms)
            bits_q = rng.choice([-1.0, 1.0], size=num_syms)
            symbols = (bits_i + 1j * bits_q) / np.sqrt(2.0)
            upsampled = np.repeat(symbols, samples_per_sym)[:n]
            # Smooth pulse shaping via FFT low-pass
            freqs = np.fft.fftfreq(n, d=1.0 / fs_hz)
            mask = np.abs(freqs) <= max(half_bw, fs_hz / n)
            shaped = np.fft.ifft(np.fft.fft(upsampled) * mask)
            carrier = np.exp(1j * 2.0 * np.pi * center_offset_hz * t)
            return self._scale_to_power_watts(shaped * carrier, p_watts)

        # Default: Band-limited Noise
        freqs = np.fft.fftfreq(n, d=1.0 / fs_hz)
        low_f = center_offset_hz - half_bw
        high_f = center_offset_hz + half_bw
        # Clamp within Nyquist zone
        low_f = max(low_f, -nyquist)
        high_f = min(high_f, nyquist)
        if high_f <= low_f:
            low_f = max(-nyquist, center_offset_hz - fs_hz / n)
            high_f = min(nyquist, center_offset_hz + fs_hz / n)
        band_mask = ((freqs >= low_f) & (freqs <= high_f)).astype(np.float64)
        if not np.any(band_mask > 0):
            nearest_idx = int(np.argmin(np.abs(freqs - center_offset_hz)))
            band_mask[nearest_idx] = 1.0
        filtered = np.fft.ifft(np.fft.fft(white) * band_mask)
        return self._scale_to_power_watts(filtered, p_watts)

    def _generate_noise(
        self,
        rng: np.random.Generator,
        t: np.ndarray,
        fs_hz: float,
    ) -> np.ndarray:
        """Generate controlled ambient/receiver noise."""
        n = len(t)
        p_watts = dbm_to_watts(self.cfg.noise.power_dbm)
        white = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.0)

        if self.cfg.noise.noise_type == "Band-limited Noise":
            bw_hz = min(self.cfg.noise.bandwidth_mhz * 1e6, 0.9 * fs_hz)
            freqs = np.fft.fftfreq(n, d=1.0 / fs_hz)
            mask = (np.abs(freqs) <= bw_hz / 2.0).astype(np.float64)
            if not np.any(mask > 0):
                mask[0] = 1.0
            filtered = np.fft.ifft(np.fft.fft(white) * mask)
            return self._scale_to_power_watts(filtered, p_watts)

        # AWGN across baseband sample rate
        return self._scale_to_power_watts(white, p_watts)

    def generate(self, seed_override: int | None = None) -> GeneratedSignals:
        """Generate all complex baseband signals and composite waveform."""
        self.validate_config()
        c = self.cfg
        seed = c.seed if seed_override is None else seed_override
        rng = np.random.default_rng(seed)

        fs_hz = c.sample_rate_mhz * 1e6
        ref_hz = c.ref_freq_mhz * 1e6
        t = np.arange(c.num_samples, dtype=np.float64) / fs_hz

        ch1_offset = (c.ch1.center_freq_mhz - c.ref_freq_mhz) * 1e6
        ch2_offset = (c.ch2.center_freq_mhz - c.ref_freq_mhz) * 1e6

        ch1_bb = self._generate_bandlimited_signal(
            rng=rng,
            t=t,
            fs_hz=fs_hz,
            center_offset_hz=ch1_offset,
            bw_hz=c.ch1.bandwidth_mhz * 1e6,
            power_dbm=c.ch1.power_dbm,
            signal_type="Modulated Signal",
        )
        ch2_bb = self._generate_bandlimited_signal(
            rng=rng,
            t=t,
            fs_hz=fs_hz,
            center_offset_hz=ch2_offset,
            bw_hz=c.ch2.bandwidth_mhz * 1e6,
            power_dbm=c.ch2.power_dbm,
            signal_type="Modulated Signal",
        )

        if c.third_signal.enabled:
            third_offset = (c.third_signal.center_freq_mhz - c.ref_freq_mhz) * 1e6
            third_bb = self._generate_bandlimited_signal(
                rng=rng,
                t=t,
                fs_hz=fs_hz,
                center_offset_hz=third_offset,
                bw_hz=c.third_signal.bandwidth_mhz * 1e6,
                power_dbm=c.third_signal.power_dbm,
                signal_type=c.third_signal.signal_type,
            )
        else:
            third_bb = np.zeros(c.num_samples, dtype=np.complex128)

        noise_bb = self._generate_noise(rng=rng, t=t, fs_hz=fs_hz)
        composite_bb = ch1_bb + ch2_bb + third_bb + noise_bb

        return GeneratedSignals(
            time_s=t,
            ch1_bb=ch1_bb,
            ch2_bb=ch2_bb,
            third_bb=third_bb,
            noise_bb=noise_bb,
            composite_bb=composite_bb,
            sample_rate_hz=fs_hz,
            ref_freq_hz=ref_hz,
        )