"""SNR and SINR calculations in linear (mW) and logarithmic (dB) scales."""

from dataclasses import dataclass
import numpy as np

from config import SimulationConfig
from signal_generator import dbm_to_mw, mw_to_dbm
from interference_detector import (
    InterferenceAssessment,
    assess_channel_interference,
    compute_inband_interference_mw,
    compute_overlap_bandwidth_mhz,
)


@dataclass
class ChannelQualityMetrics:
    """Complete quality metrics for one receiver channel."""
    channel_name: str
    center_freq_mhz: float
    bandwidth_mhz: float
    signal_power_dbm: float
    signal_power_mw: float
    noise_power_inband_mw: float
    noise_power_inband_dbm: float
    snr_db: float
    sinr_before_db: float
    sinr_after_db: float
    sinr_delta_db: float
    quality_label: str
    interference: InterferenceAssessment


def compute_inband_noise_mw(
    noise_power_dbm: float,
    noise_bw_mhz: float,
    receiver_bw_mhz: float,
    noise_type: str,
) -> float:
    """Compute noise power (mW) inside the receiver bandwidth."""
    total_noise_mw = dbm_to_mw(noise_power_dbm)
    if noise_type == "AWGN":
        # Noise power spectral density is uniform across noise_bw_mhz
        pass
    ratio = min(1.0, max(0.0, receiver_bw_mhz / max(noise_bw_mhz, 1e-9)))
    return float(total_noise_mw * ratio)


def calculate_snr_db(signal_mw: float, noise_mw: float) -> float:
    """SNR(dB) = 10 * log10(P_signal / P_noise)."""
    safe_noise = max(float(noise_mw), 1e-30)
    safe_sig = max(float(signal_mw), 1e-30)
    return float(10.0 * np.log10(safe_sig / safe_noise))


def calculate_sinr_db(signal_mw: float, interference_mw: float, noise_mw: float) -> float:
    """SINR(dB) = 10 * log10(P_signal / (P_interference + P_noise))."""
    denom = max(float(interference_mw) + float(noise_mw), 1e-30)
    safe_sig = max(float(signal_mw), 1e-30)
    return float(10.0 * np.log10(safe_sig / denom))


def quality_label_from_sinr(sinr_db: float) -> str:
    """Human-readable link quality label based on SINR (dB)."""
    if sinr_db >= 20.0:
        return "Excellent Reception"
    if sinr_db >= 10.0:
        return "Good Reception"
    if sinr_db >= 3.0:
        return "Fair Reception"
    return "Poor Reception"


def evaluate_channel_quality(
    cfg: SimulationConfig,
    ch_name: str,
    ch_center_mhz: float,
    ch_power_dbm: float,
    ch_bw_mhz: float,
) -> ChannelQualityMetrics:
    """Compute in-band signal power, noise power, SNR, SINR before/after third signal, and status."""
    sig_mw = dbm_to_mw(ch_power_dbm)
    noise_inband_mw = compute_inband_noise_mw(
        noise_power_dbm=cfg.noise.power_dbm,
        noise_bw_mhz=cfg.noise.bandwidth_mhz,
        receiver_bw_mhz=ch_bw_mhz,
        noise_type=cfg.noise.noise_type,
    )
    noise_inband_dbm = mw_to_dbm(noise_inband_mw)
    snr_db = calculate_snr_db(sig_mw, noise_inband_mw)
    sinr_before_db = snr_db  # Before third signal is introduced

    third = cfg.third_signal
    int_power_mw = dbm_to_mw(third.power_dbm) if third.enabled else 0.0
    overlap_mhz = (
        compute_overlap_bandwidth_mhz(ch_center_mhz, ch_bw_mhz, third.center_freq_mhz, third.bandwidth_mhz)
        if third.enabled
        else 0.0
    )
    int_inband_mw = (
        compute_inband_interference_mw(int_power_mw, third.bandwidth_mhz, overlap_mhz)
        if third.enabled
        else 0.0
    )

    sinr_after_db = calculate_sinr_db(sig_mw, int_inband_mw, noise_inband_mw)
    sinr_delta_db = float(sinr_after_db - sinr_before_db)

    assessment = assess_channel_interference(
        channel_name=ch_name,
        ch_center_mhz=ch_center_mhz,
        ch_bw_mhz=ch_bw_mhz,
        ch_power_dbm=ch_power_dbm,
        third_enabled=third.enabled,
        int_center_mhz=third.center_freq_mhz,
        int_bw_mhz=third.bandwidth_mhz,
        int_power_dbm=third.power_dbm,
        int_power_mw=int_power_mw,
        sinr_db=sinr_after_db,
    )

    return ChannelQualityMetrics(
        channel_name=ch_name,
        center_freq_mhz=float(ch_center_mhz),
        bandwidth_mhz=float(ch_bw_mhz),
        signal_power_dbm=float(ch_power_dbm),
        signal_power_mw=float(sig_mw),
        noise_power_inband_mw=float(noise_inband_mw),
        noise_power_inband_dbm=float(noise_inband_dbm),
        snr_db=float(snr_db),
        sinr_before_db=float(sinr_before_db),
        sinr_after_db=float(sinr_after_db),
        sinr_delta_db=sinr_delta_db,
        quality_label=quality_label_from_sinr(sinr_after_db),
        interference=assessment,
    )