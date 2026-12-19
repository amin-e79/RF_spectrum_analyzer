"""Export analysis results and summaries to CSV and PDF reports."""

from datetime import datetime
from typing import List
import pandas as pd

from config import SimulationConfig
from fft_analyzer import FFTAnalysisResult
from sinr_calculator import ChannelQualityMetrics


def build_results_dataframe(
    cfg: SimulationConfig,
    fft_res: FFTAnalysisResult,
    metrics_list: List[ChannelQualityMetrics],
) -> pd.DataFrame:
    """Create a tabular pandas DataFrame summarizing per-channel results."""
    rows = []
    for m in metrics_list:
        rows.append(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "channel": m.channel_name,
                "center_freq_mhz": round(m.center_freq_mhz, 4),
                "signal_power_dbm": round(m.signal_power_dbm, 3),
                "bandwidth_mhz": round(m.bandwidth_mhz, 4),
                "overlap_bw_mhz": round(m.interference.overlap_bw_mhz, 4),
                "interference_inband_mw": round(m.interference.interference_power_inband_mw, 6),
                "interference_inband_dbm": round(m.interference.interference_power_inband_dbm, 3),
                "snr_db": round(m.snr_db, 3),
                "sinr_before_db": round(m.sinr_before_db, 3),
                "sinr_after_db": round(m.sinr_after_db, 3),
                "sinr_delta_db": round(m.sinr_delta_db, 3),
                "interference_status": m.interference.status,
                "link_quality": m.quality_label,
                "fft_resolution_mhz": round(fft_res.freq_resolution_mhz, 6),
                "noise_floor_dbm": round(fft_res.noise_floor_dbm, 3),
                "third_signal_enabled": cfg.third_signal.enabled,
                "third_signal_type": cfg.third_signal.signal_type if cfg.third_signal.enabled else "None",
                "third_signal_freq_mhz": round(cfg.third_signal.center_freq_mhz, 4) if cfg.third_signal.enabled else None,
                "third_signal_power_dbm": round(cfg.third_signal.power_dbm, 3) if cfg.third_signal.enabled else None,
                "third_signal_bw_mhz": round(cfg.third_signal.bandwidth_mhz, 4) if cfg.third_signal.enabled else None,
            }
        )
    return pd.DataFrame(rows)


def export_results_csv(
    filepath: str,
    cfg: SimulationConfig,
    fft_res: FFTAnalysisResult,
    metrics_list: List[ChannelQualityMetrics],
) -> None:
    """Save analysis results to a CSV file."""
    df = build_results_dataframe(cfg, fft_res, metrics_list)
    df.to_csv(filepath, index=False, encoding="utf-8")


def format_text_report(
    cfg: SimulationConfig,
    fft_res: FFTAnalysisResult,
    metrics_list: List[ChannelQualityMetrics],
) -> str:
    """Format a structured multi-channel analysis report string."""
    detected_count = 2 + (1 if cfg.third_signal.enabled else 0)
    lines = [
        "=== RF SPECTRUM & INTERFERENCE ANALYSIS REPORT (SIMULATION) ===",
        f"Detected Signals Count: {detected_count}",
        f"FFT Points: {cfg.fft_points} | Window: {cfg.window_type} | Delta f: {fft_res.freq_resolution_mhz:.6f} MHz ({fft_res.freq_resolution_hz:.1f} Hz)",
        f"Estimated Noise Floor: {fft_res.noise_floor_dbm:.2f} dBm | Ambient Noise: {cfg.noise.power_dbm:.2f} dBm ({cfg.noise.noise_type})",
        "",
        f"Signal 1 ({cfg.ch1.name}): Fc = {cfg.ch1.center_freq_mhz:.3f} MHz | Power = {cfg.ch1.power_dbm:.2f} dBm | BW = {cfg.ch1.bandwidth_mhz:.3f} MHz",
        f"Signal 2 ({cfg.ch2.name}): Fc = {cfg.ch2.center_freq_mhz:.3f} MHz | Power = {cfg.ch2.power_dbm:.2f} dBm | BW = {cfg.ch2.bandwidth_mhz:.3f} MHz",
    ]
    if cfg.third_signal.enabled:
        lines.append(
            f"Signal 3 (Third / {cfg.third_signal.signal_type}): Fc = {cfg.third_signal.center_freq_mhz:.3f} MHz | "
            f"Power = {cfg.third_signal.power_dbm:.2f} dBm | BW = {cfg.third_signal.bandwidth_mhz:.3f} MHz"
        )
    else:
        lines.append("Signal 3: Not Present")

    lines.append("")
    for m in metrics_list:
        lines.extend(
            [
                f"--- {m.channel_name} ---",
                f"Frequency Separation: {m.interference.freq_separation_mhz:.3f} MHz",
                f"Spectral Overlap: {m.interference.overlap_bw_mhz:.3f} MHz ({m.interference.overlap_ratio_channel * 100:.1f}% of channel)",
                f"In-band Interference Power: {m.interference.interference_power_inband_dbm:.2f} dBm ({m.interference.interference_power_inband_mw:.6f} mW)",
                f"SNR: {m.snr_db:.2f} dB",
                f"SINR (Before Third Signal): {m.sinr_before_db:.2f} dB",
                f"SINR (After Third Signal):  {m.sinr_after_db:.2f} dB (Delta: {m.sinr_delta_db:+.2f} dB)",
                f"Interference Status: {m.interference.status}",
                f"Link Quality: {m.quality_label}",
                "",
            ]
        )

    strong_channels = [m.channel_name for m in metrics_list if m.interference.status == "Strong Interference"]
    possible_channels = [m.channel_name for m in metrics_list if m.interference.status == "Possible Interference"]

    if strong_channels:
        final_summary = f"Final Conclusion: Strong physical interference detected affecting {', '.join(strong_channels)}."
    elif possible_channels:
        final_summary = f"Final Conclusion: Possible physical interference affecting {', '.join(possible_channels)}."
    else:
        final_summary = "Final Conclusion: No significant physical interference detected across primary channels."

    lines.append(final_summary)
    return "\n".join(lines)


def export_results_pdf(
    filepath: str,
    cfg: SimulationConfig,
    fft_res: FFTAnalysisResult,
    metrics_list: List[ChannelQualityMetrics],
) -> None:
    """Export report summary to a PDF file using reportlab."""
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(filepath, pagesize=A4)
    _, height = A4
    y = height - 45
    report_text = format_text_report(cfg, fft_res, metrics_list)

    for line in report_text.splitlines():
        if y < 45:
            c.showPage()
            y = height - 45
        c.setFont("Helvetica-Bold" if line.startswith(("===", "---", "Final Conclusion")) else "Helvetica", 9.5)
        c.drawString(40, y, line[:115])
        y -= 14

    c.save()