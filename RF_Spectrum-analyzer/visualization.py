"""Matplotlib plotting helpers for all five required lab visualizations."""

from typing import List
import numpy as np
from matplotlib.figure import Figure

from config import SimulationConfig
from fft_analyzer import FFTAnalysisResult
from sinr_calculator import ChannelQualityMetrics


DARK_BG = "#141820"
PANEL_BG = "#1B212C"
TEXT_COLOR = "#E6EDF3"
GRID_COLOR = "#2D3748"
CH1_COLOR = "#22D3EE"      # Cyan
CH2_COLOR = "#34D399"      # Emerald
THIRD_COLOR = "#F97316"    # Orange
NOISE_COLOR = "#94A3B8"    # Slate


def _style_axis(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.set_title(title, color=TEXT_COLOR, fontsize=10, fontweight="bold", pad=6)
    ax.set_xlabel(xlabel, color=TEXT_COLOR, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_COLOR, fontsize=9)
    ax.tick_params(colors=TEXT_COLOR, labelsize=8)
    ax.grid(True, linestyle="--", linewidth=0.5, color=GRID_COLOR, alpha=0.8)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)


def render_all_plots(
    fig: Figure,
    cfg: SimulationConfig,
    fft_res: FFTAnalysisResult,
    metrics_list: List[ChannelQualityMetrics],
) -> None:
    """Render all 5 plots cleanly onto a single Matplotlib Figure."""
    fig.clear()
    fig.patch.set_facecolor(DARK_BG)

    # Layout: top row (2 plots), middle row (2 plots), bottom row (1 wide plot)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.05, 0.95], hspace=0.55, wspace=0.28)
    ax_spec = fig.add_subplot(gs[0, 0])
    ax_pwr = fig.add_subplot(gs[0, 1])
    ax_overlap = fig.add_subplot(gs[1, 0])
    ax_spectrogram = fig.add_subplot(gs[1, 1])
    ax_sinr = fig.add_subplot(gs[2, :])

    # 1. Frequency Spectrum (FFT)
    _style_axis(ax_spec, "1. Frequency Spectrum (FFT)", "Frequency (MHz)", "Power (dBm)")
    ax_spec.plot(fft_res.freqs_mhz, fft_res.spectrum_dbm, color="#60A5FA", linewidth=1.0, label="Composite FFT")
    ax_spec.axhline(
        fft_res.noise_floor_dbm,
        color=NOISE_COLOR,
        linestyle=":",
        linewidth=1.0,
        label=f"Noise Floor ({fft_res.noise_floor_dbm:.1f} dBm)",
    )
    ax_spec.axvline(cfg.ch1.center_freq_mhz, color=CH1_COLOR, linestyle="--", linewidth=1.0, label=f"{cfg.ch1.name} Fc")
    ax_spec.axvspan(
        cfg.ch1.center_freq_mhz - cfg.ch1.bandwidth_mhz / 2.0,
        cfg.ch1.center_freq_mhz + cfg.ch1.bandwidth_mhz / 2.0,
        color=CH1_COLOR,
        alpha=0.12,
    )
    ax_spec.axvline(cfg.ch2.center_freq_mhz, color=CH2_COLOR, linestyle="--", linewidth=1.0, label=f"{cfg.ch2.name} Fc")
    ax_spec.axvspan(
        cfg.ch2.center_freq_mhz - cfg.ch2.bandwidth_mhz / 2.0,
        cfg.ch2.center_freq_mhz + cfg.ch2.bandwidth_mhz / 2.0,
        color=CH2_COLOR,
        alpha=0.12,
    )
    if cfg.third_signal.enabled:
        ax_spec.axvline(
            cfg.third_signal.center_freq_mhz,
            color=THIRD_COLOR,
            linestyle="-.",
            linewidth=1.1,
            label="Third Signal Fc",
        )
        ax_spec.axvspan(
            cfg.third_signal.center_freq_mhz - cfg.third_signal.bandwidth_mhz / 2.0,
            cfg.third_signal.center_freq_mhz + cfg.third_signal.bandwidth_mhz / 2.0,
            color=THIRD_COLOR,
            alpha=0.15,
        )
    if fft_res.peaks:
        pk_f = [p.freq_mhz for p in fft_res.peaks[:4]]
        pk_p = [p.power_dbm for p in fft_res.peaks[:4]]
        ax_spec.scatter(pk_f, pk_p, color="#FACC15", s=18, zorder=5, label="Peaks")
    ax_spec.legend(loc="upper right", fontsize=7, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    # 2. Signal Power Comparison (Bar Chart)
    _style_axis(ax_pwr, "2. Signal Power Comparison", "Signal", "Power (dBm)")
    sig_names = [cfg.ch1.name, cfg.ch2.name]
    sig_powers = [cfg.ch1.power_dbm, cfg.ch2.power_dbm]
    sig_colors = [CH1_COLOR, CH2_COLOR]
    if cfg.third_signal.enabled:
        sig_names.append("Third Signal")
        sig_powers.append(cfg.third_signal.power_dbm)
        sig_colors.append(THIRD_COLOR)
    bars = ax_pwr.bar(sig_names, sig_powers, color=sig_colors, width=0.45)
    for bar, val in zip(bars, sig_powers):
        ax_pwr.text(
            bar.get_x() + bar.get_width() / 2.0,
            val,
            f"{val:.1f} dBm",
            ha="center",
            va="bottom",
            color=TEXT_COLOR,
            fontsize=8,
        )

    # 3. Spectral Overlap
    _style_axis(ax_overlap, "3. Spectral Overlap & Bandwidth", "Frequency (MHz)", "Channel Level")
    ch_rows = [
        (cfg.ch1.name, cfg.ch1.center_freq_mhz, cfg.ch1.bandwidth_mhz, 1.0, CH1_COLOR),
        (cfg.ch2.name, cfg.ch2.center_freq_mhz, cfg.ch2.bandwidth_mhz, 2.0, CH2_COLOR),
    ]
    for label, fc, bw, y_pos, col in ch_rows:
        ax_overlap.barh(y_pos, bw, left=fc - bw / 2.0, height=0.35, color=col, alpha=0.45, edgecolor=col, label=label)
    if cfg.third_signal.enabled:
        t_fc = cfg.third_signal.center_freq_mhz
        t_bw = cfg.third_signal.bandwidth_mhz
        ax_overlap.axvspan(t_fc - t_bw / 2.0, t_fc + t_bw / 2.0, color=THIRD_COLOR, alpha=0.22, label="Third Signal BW")
        for m in metrics_list:
            ov = m.interference.overlap_bw_mhz
            if ov > 0:
                y_pos = 1.0 if m.channel_name == cfg.ch1.name else 2.0
                ov_low = max(m.center_freq_mhz - m.bandwidth_mhz / 2.0, t_fc - t_bw / 2.0)
                ax_overlap.barh(y_pos, ov, left=ov_low, height=0.35, color="#EF4444", alpha=0.85, label="Overlap" if y_pos == 1.0 else "")
    ax_overlap.set_yticks([1.0, 2.0])
    ax_overlap.set_yticklabels([cfg.ch1.name, cfg.ch2.name], color=TEXT_COLOR, fontsize=8)
    ax_overlap.set_ylim(0.4, 2.6)
    ax_overlap.legend(loc="upper right", fontsize=7, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    # 4. Spectrogram
    _style_axis(ax_spectrogram, "4. Spectrogram", "Time (ms)", "Frequency (MHz)")
    if fft_res.spec_times_ms.size > 0 and fft_res.spec_freqs_mhz.size > 0:
        pcm = ax_spectrogram.pcolormesh(
            fft_res.spec_times_ms,
            fft_res.spec_freqs_mhz,
            fft_res.spec_power_dbm,
            shading="auto",
            cmap="magma",
        )
        cbar = fig.colorbar(pcm, ax=ax_spectrogram, pad=0.02)
        cbar.ax.tick_params(colors=TEXT_COLOR, labelsize=7)
        cbar.set_label("dBm", color=TEXT_COLOR, fontsize=8)

    # 5. SINR Comparison (Before vs After Third Signal)
    _style_axis(ax_sinr, "5. SINR Comparison (Before vs. After Third Signal)", "Channel", "SINR (dB)")
    ch_labels = [m.channel_name for m in metrics_list]
    sinr_before = [m.sinr_before_db for m in metrics_list]
    sinr_after = [m.sinr_after_db for m in metrics_list]

    x_idx = np.arange(len(ch_labels), dtype=np.float64)
    width = 0.28
    b1 = ax_sinr.bar(x_idx - width / 2.0, sinr_before, width=width, color="#38BDF8", label="SINR Before (dB)")
    b2 = ax_sinr.bar(x_idx + width / 2.0, sinr_after, width=width, color="#F43F5E", label="SINR After (dB)")

    for bar, val in zip(b1, sinr_before):
        ax_sinr.text(bar.get_x() + bar.get_width() / 2.0, val, f"{val:.1f}", ha="center", va="bottom", color=TEXT_COLOR, fontsize=8)
    for bar, val in zip(b2, sinr_after):
        ax_sinr.text(bar.get_x() + bar.get_width() / 2.0, val, f"{val:.1f}", ha="center", va="bottom", color=TEXT_COLOR, fontsize=8)

    ax_sinr.set_xticks(x_idx)
    ax_sinr.set_xticklabels(ch_labels, color=TEXT_COLOR, fontsize=8)
    ax_sinr.legend(loc="upper right", fontsize=8, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)