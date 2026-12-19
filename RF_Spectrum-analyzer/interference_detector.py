"""Physical/spectral interference overlap and risk classification module.

Note: Reports physical spectral overlap, in-band interference power, and SINR-based
status only. Does not infer transmitter identity, intent, or jammer classification.
"""

from dataclasses import dataclass
from typing import Tuple


STATUS_NO_INTERFERENCE = "No Significant Interference"
STATUS_POSSIBLE_INTERFERENCE = "Possible Interference"
STATUS_STRONG_INTERFERENCE = "Strong Interference"


@dataclass
class InterferenceAssessment:
    """Interference metrics and physical status for a single primary channel."""
    channel_name: str
    freq_separation_mhz: float
    overlap_bw_mhz: float
    overlap_ratio_channel: float
    overlap_ratio_interferer: float
    power_diff_db: float
    interference_power_inband_mw: float
    interference_power_inband_dbm: float
    sinr_db: float
    status: str


def compute_overlap_bandwidth_mhz(
    ch_center_mhz: float,
    ch_bw_mhz: float,
    int_center_mhz: float,
    int_bw_mhz: float,
) -> float:
    """Compute frequency overlap bandwidth (MHz) between two rectangular bands."""
    ch_low = ch_center_mhz - ch_bw_mhz / 2.0
    ch_high = ch_center_mhz + ch_bw_mhz / 2.0
    int_low = int_center_mhz - int_bw_mhz / 2.0
    int_high = int_center_mhz + int_bw_mhz / 2.0

    overlap = min(ch_high, int_high) - max(ch_low, int_low)
    return float(max(0.0, overlap))


def compute_inband_interference_mw(
    int_power_mw: float,
    int_bw_mhz: float,
    overlap_bw_mhz: float,
) -> float:
    """Compute linear interference power (mW) falling inside the receiver bandwidth."""
    if overlap_bw_mhz <= 0.0 or int_bw_mhz <= 0.0:
        return 0.0
    fraction = min(1.0, max(0.0, overlap_bw_mhz / int_bw_mhz))
    return float(int_power_mw * fraction)


def classify_interference_status(
    overlap_bw_mhz: float,
    sinr_db: float,
    power_diff_db: float,
) -> Tuple[str, str]:
    """Classify physical interference status into one of three defined states."""
    if overlap_bw_mhz <= 1e-9 or sinr_db >= 15.0:
        return STATUS_NO_INTERFERENCE, "Good Reception"
    if sinr_db < 3.0 or (overlap_bw_mhz > 0.0 and power_diff_db >= 6.0 and sinr_db < 8.0):
        return STATUS_STRONG_INTERFERENCE, "Degraded / High Interference"
    return STATUS_POSSIBLE_INTERFERENCE, "Moderate / Possible Interference"


def assess_channel_interference(
    channel_name: str,
    ch_center_mhz: float,
    ch_bw_mhz: float,
    ch_power_dbm: float,
    third_enabled: bool,
    int_center_mhz: float,
    int_bw_mhz: float,
    int_power_dbm: float,
    int_power_mw: float,
    sinr_db: float,
) -> InterferenceAssessment:
    """Evaluate interference metrics for one primary channel against the third signal."""
    freq_sep_mhz = abs(int_center_mhz - ch_center_mhz)
    power_diff_db = int_power_dbm - ch_power_dbm

    if not third_enabled:
        return InterferenceAssessment(
            channel_name=channel_name,
            freq_separation_mhz=float(freq_sep_mhz),
            overlap_bw_mhz=0.0,
            overlap_ratio_channel=0.0,
            overlap_ratio_interferer=0.0,
            power_diff_db=float(power_diff_db),
            interference_power_inband_mw=0.0,
            interference_power_inband_dbm=-200.0,
            sinr_db=float(sinr_db),
            status=STATUS_NO_INTERFERENCE,
        )

    overlap_mhz = compute_overlap_bandwidth_mhz(ch_center_mhz, ch_bw_mhz, int_center_mhz, int_bw_mhz)
    overlap_ch_ratio = min(1.0, overlap_mhz / max(ch_bw_mhz, 1e-9))
    overlap_int_ratio = min(1.0, overlap_mhz / max(int_bw_mhz, 1e-9))
    int_inband_mw = compute_inband_interference_mw(int_power_mw, int_bw_mhz, overlap_mhz)
    int_inband_dbm = 10.0 * (float(__import__("math").log10(int_inband_mw))) if int_inband_mw > 1e-30 else -200.0

    status, _ = classify_interference_status(
        overlap_bw_mhz=overlap_mhz,
        sinr_db=sinr_db,
        power_diff_db=power_diff_db,
    )

    return InterferenceAssessment(
        channel_name=channel_name,
        freq_separation_mhz=float(freq_sep_mhz),
        overlap_bw_mhz=float(overlap_mhz),
        overlap_ratio_channel=float(overlap_ch_ratio),
        overlap_ratio_interferer=float(overlap_int_ratio),
        power_diff_db=float(power_diff_db),
        interference_power_inband_mw=float(int_inband_mw),
        interference_power_inband_dbm=float(int_inband_dbm),
        sinr_db=float(sinr_db),
        status=status,
    )