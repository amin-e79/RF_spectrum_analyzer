"""Automated scientific and unit verification suite for the RF simulation system."""

import math
import unittest

from config import SimulationConfig, ChannelConfig, ThirdSignalConfig, NoiseConfig
from signal_generator import SignalGenerator, dbm_to_mw
from fft_analyzer import compute_fft_spectrum
from sinr_calculator import evaluate_channel_quality
from interference_detector import (
    STATUS_NO_INTERFERENCE,
    STATUS_POSSIBLE_INTERFERENCE,
    STATUS_STRONG_INTERFERENCE,
)


class TestRFAnalyzerSuite(unittest.TestCase):
    """Five automated scenarios covering no interference, co-channel, out-of-band, and partial overlap."""

    def test_1_two_channels_well_separated_no_third_signal(self) -> None:
        cfg = SimulationConfig(
            sample_rate_mhz=60.0,
            ref_freq_mhz=2430.0,
            num_samples=4096,
            fft_points=4096,
            ch1=ChannelConfig("Channel 1", 2410.0, -50.0, 4.0),
            ch2=ChannelConfig("Channel 2", 2450.0, -50.0, 4.0),
            third_signal=ThirdSignalConfig(enabled=False),
            noise=NoiseConfig("AWGN", -90.0, 60.0),
        )
        m1 = evaluate_channel_quality(cfg, cfg.ch1.name, cfg.ch1.center_freq_mhz, cfg.ch1.power_dbm, cfg.ch1.bandwidth_mhz)
        m2 = evaluate_channel_quality(cfg, cfg.ch2.name, cfg.ch2.center_freq_mhz, cfg.ch2.power_dbm, cfg.ch2.bandwidth_mhz)

        # Manual check: P_sig = -50 dBm, P_noise_total = -90 dBm, BW ratio = 4/60 -> P_noise_inband = P_noise_mw * (4/60)
        expected_noise_mw = dbm_to_mw(-90.0) * (4.0 / 60.0)
        expected_snr_db = 10.0 * math.log10(dbm_to_mw(-50.0) / expected_noise_mw)

        self.assertAlmostEqual(m1.snr_db, expected_snr_db, places=4)
        self.assertAlmostEqual(m1.sinr_before_db, m1.sinr_after_db, places=6)
        self.assertEqual(m1.interference.status, STATUS_NO_INTERFERENCE)
        self.assertEqual(m2.interference.status, STATUS_NO_INTERFERENCE)

    def test_2_third_signal_co_channel_with_channel_1(self) -> None:
        cfg = SimulationConfig(
            sample_rate_mhz=60.0,
            ref_freq_mhz=2430.0,
            num_samples=4096,
            fft_points=4096,
            ch1=ChannelConfig("Channel 1", 2412.0, -55.0, 5.0),
            ch2=ChannelConfig("Channel 2", 2445.0, -55.0, 5.0),
            third_signal=ThirdSignalConfig(
                enabled=True,
                signal_type="Band-limited Noise",
                center_freq_mhz=2412.0,
                power_dbm=-40.0,
                bandwidth_mhz=5.0,
            ),
            noise=NoiseConfig("AWGN", -95.0, 60.0),
        )
        m1 = evaluate_channel_quality(cfg, cfg.ch1.name, cfg.ch1.center_freq_mhz, cfg.ch1.power_dbm, cfg.ch1.bandwidth_mhz)
        m2 = evaluate_channel_quality(cfg, cfg.ch2.name, cfg.ch2.center_freq_mhz, cfg.ch2.power_dbm, cfg.ch2.bandwidth_mhz)

        # Manual SINR check for Channel 1
        p_sig = dbm_to_mw(-55.0)
        p_int = dbm_to_mw(-40.0)
        p_noi = dbm_to_mw(-95.0) * (5.0 / 60.0)
        expected_sinr_ch1 = 10.0 * math.log10(p_sig / (p_int + p_noi))

        self.assertAlmostEqual(m1.interference.overlap_bw_mhz, 5.0, places=5)
        self.assertAlmostEqual(m1.sinr_after_db, expected_sinr_ch1, places=4)
        self.assertEqual(m1.interference.status, STATUS_STRONG_INTERFERENCE)
        self.assertEqual(m2.interference.status, STATUS_NO_INTERFERENCE)

    def test_3_third_signal_co_channel_with_channel_2(self) -> None:
        cfg = SimulationConfig(
            sample_rate_mhz=60.0,
            ref_freq_mhz=2430.0,
            num_samples=4096,
            fft_points=4096,
            ch1=ChannelConfig("Channel 1", 2412.0, -55.0, 5.0),
            ch2=ChannelConfig("Channel 2", 2442.0, -55.0, 5.0),
            third_signal=ThirdSignalConfig(
                enabled=True,
                signal_type="Single Tone",
                center_freq_mhz=2442.0,
                power_dbm=-42.0,
                bandwidth_mhz=5.0,
            ),
            noise=NoiseConfig("AWGN", -95.0, 60.0),
        )
        m1 = evaluate_channel_quality(cfg, cfg.ch1.name, cfg.ch1.center_freq_mhz, cfg.ch1.power_dbm, cfg.ch1.bandwidth_mhz)
        m2 = evaluate_channel_quality(cfg, cfg.ch2.name, cfg.ch2.center_freq_mhz, cfg.ch2.power_dbm, cfg.ch2.bandwidth_mhz)

        self.assertEqual(m1.interference.status, STATUS_NO_INTERFERENCE)
        self.assertAlmostEqual(m2.interference.overlap_bw_mhz, 5.0, places=5)
        self.assertEqual(m2.interference.status, STATUS_STRONG_INTERFERENCE)

    def test_4_third_signal_out_of_band_for_both_channels(self) -> None:
        cfg = SimulationConfig(
            sample_rate_mhz=80.0,
            ref_freq_mhz=2440.0,
            num_samples=4096,
            fft_points=4096,
            ch1=ChannelConfig("Channel 1", 2415.0, -55.0, 4.0),
            ch2=ChannelConfig("Channel 2", 2435.0, -55.0, 4.0),
            third_signal=ThirdSignalConfig(
                enabled=True,
                signal_type="Band-limited Noise",
                center_freq_mhz=2465.0,
                power_dbm=-20.0,  # High power, but completely outside both channels
                bandwidth_mhz=4.0,
            ),
            noise=NoiseConfig("AWGN", -90.0, 80.0),
        )
        m1 = evaluate_channel_quality(cfg, cfg.ch1.name, cfg.ch1.center_freq_mhz, cfg.ch1.power_dbm, cfg.ch1.bandwidth_mhz)
        m2 = evaluate_channel_quality(cfg, cfg.ch2.name, cfg.ch2.center_freq_mhz, cfg.ch2.power_dbm, cfg.ch2.bandwidth_mhz)

        self.assertAlmostEqual(m1.interference.overlap_bw_mhz, 0.0, places=6)
        self.assertAlmostEqual(m2.interference.overlap_bw_mhz, 0.0, places=6)
        self.assertEqual(m1.interference.status, STATUS_NO_INTERFERENCE)
        self.assertEqual(m2.interference.status, STATUS_NO_INTERFERENCE)

    def test_5_partial_spectral_overlap_and_fft_resolution(self) -> None:
        # Ch1: [2410, 2416] (bw 6 MHz), Third: [2414, 2420] (bw 6 MHz) -> overlap = 2 MHz (1/3 of third signal)
        cfg = SimulationConfig(
            sample_rate_mhz=50.0,
            ref_freq_mhz=2425.0,
            num_samples=4096,
            fft_points=2048,
            ch1=ChannelConfig("Channel 1", 2413.0, -55.0, 6.0),
            ch2=ChannelConfig("Channel 2", 2440.0, -55.0, 6.0),
            third_signal=ThirdSignalConfig(
                enabled=True,
                signal_type="Band-limited Noise",
                center_freq_mhz=2417.0,
                power_dbm=-50.0,
                bandwidth_mhz=6.0,
            ),
            noise=NoiseConfig("AWGN", -95.0, 50.0),
        )
        gen = SignalGenerator(cfg)
        sig = gen.generate()
        fft_res = compute_fft_spectrum(
            sig.composite_bb, sig.sample_rate_hz, sig.ref_freq_hz, cfg.fft_points, cfg.window_type
        )
        m1 = evaluate_channel_quality(cfg, cfg.ch1.name, cfg.ch1.center_freq_mhz, cfg.ch1.power_dbm, cfg.ch1.bandwidth_mhz)

        expected_overlap_mhz = 2.0
        expected_int_inband_mw = dbm_to_mw(-50.0) * (2.0 / 6.0)
        expected_noise_inband_mw = dbm_to_mw(-95.0) * (6.0 / 50.0)
        expected_sinr = 10.0 * math.log10(dbm_to_mw(-55.0) / (expected_int_inband_mw + expected_noise_inband_mw))

        self.assertAlmostEqual(fft_res.freq_resolution_hz, 50e6 / 2048.0, places=3)
        self.assertAlmostEqual(m1.interference.overlap_bw_mhz, expected_overlap_mhz, places=5)
        self.assertAlmostEqual(m1.interference.interference_power_inband_mw, expected_int_inband_mw, places=9)
        self.assertAlmostEqual(m1.sinr_after_db, expected_sinr, places=4)
        self.assertIn(m1.interference.status, (STATUS_POSSIBLE_INTERFERENCE, STATUS_STRONG_INTERFERENCE))


if __name__ == "__main__":
    unittest.main(verbosity=2)