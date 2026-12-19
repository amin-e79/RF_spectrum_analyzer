"""Configuration constants, localization dictionary, and default experiment parameters."""

from dataclasses import dataclass, field
from typing import Dict, Any
import json
from pathlib import Path


IMPEDANCE_OHMS: float = 50.0
SUPPORTED_WINDOWS = ("hann", "hamming", "blackman", "rect")
SUPPORTED_SIGNAL_TYPES = ("Single Tone", "Multi-tone", "Band-limited Noise", "Modulated Signal")
SUPPORTED_NOISE_TYPES = ("AWGN", "Band-limited Noise")


TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "en": {
        "app_title": "RF Spectrum Analyzer & Interference Detection System (Simulation)",
        "analyze": "Analyze Signals",
        "reset": "Reset",
        "add_signal": "Add Signal",
        "remove_signal": "Remove Signal",
        "start_sim": "Start Simulation",
        "stop_sim": "Stop Simulation",
        "save_results": "Save Results (CSV)",
        "export_pdf": "Export PDF",
        "load_config": "Load Configuration",
        "default_params": "Default Parameters",
    },
    "fa": {
        "app_title": "تحلیلگر طیف RF و سامانه تشخیص تداخل (شبیه‌ساز آزمایشگاهی)",
        "analyze": "تحلیل سیگنال‌ها",
        "reset": "بازنشانی",
        "add_signal": "افزودن سیگنال سوم",
        "remove_signal": "حذف سیگنال سوم",
        "start_sim": "شروع شبیه‌سازی",
        "stop_sim": "توقف شبیه‌سازی",
        "save_results": "ذخیره نتایج (CSV)",
        "export_pdf": "خروجی PDF",
        "load_config": "بارگذاری تنظیمات",
        "default_params": "مقادیر پیش‌فرض",
    },
}


@dataclass
class ChannelConfig:
    """Configuration for a primary communication channel."""
    name: str
    center_freq_mhz: float
    power_dbm: float
    bandwidth_mhz: float


@dataclass
class ThirdSignalConfig:
    """Configuration for the optional third signal (interferer / test signal)."""
    enabled: bool = True
    signal_type: str = "Band-limited Noise"
    center_freq_mhz: float = 2412.0
    power_dbm: float = -45.0
    bandwidth_mhz: float = 5.0


@dataclass
class NoiseConfig:
    """Configuration for ambient/receiver noise."""
    noise_type: str = "AWGN"
    power_dbm: float = -95.0
    bandwidth_mhz: float = 40.0


@dataclass
class SimulationConfig:
    """Complete simulation and DSP configuration."""
    sample_rate_mhz: float = 40.0
    ref_freq_mhz: float = 2420.0
    num_samples: int = 8192
    fft_points: int = 8192
    window_type: str = "hann"
    seed: int = 42
    sim_interval_sec: float = 0.6
    language: str = "en"
    ch1: ChannelConfig = field(
        default_factory=lambda: ChannelConfig(
            name="Channel 1", center_freq_mhz=2412.0, power_dbm=-55.0, bandwidth_mhz=5.0
        )
    )
    ch2: ChannelConfig = field(
        default_factory=lambda: ChannelConfig(
            name="Channel 2", center_freq_mhz=2437.0, power_dbm=-58.0, bandwidth_mhz=5.0
        )
    )
    third_signal: ThirdSignalConfig = field(default_factory=ThirdSignalConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_rate_mhz": self.sample_rate_mhz,
            "ref_freq_mhz": self.ref_freq_mhz,
            "num_samples": self.num_samples,
            "fft_points": self.fft_points,
            "window_type": self.window_type,
            "seed": self.seed,
            "sim_interval_sec": self.sim_interval_sec,
            "language": self.language,
            "ch1": self.ch1.__dict__,
            "ch2": self.ch2.__dict__,
            "third_signal": self.third_signal.__dict__,
            "noise": self.noise.__dict__,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SimulationConfig":
        return cls(
            sample_rate_mhz=float(data.get("sample_rate_mhz", 40.0)),
            ref_freq_mhz=float(data.get("ref_freq_mhz", 2420.0)),
            num_samples=int(data.get("num_samples", 8192)),
            fft_points=int(data.get("fft_points", 8192)),
            window_type=str(data.get("window_type", "hann")),
            seed=int(data.get("seed", 42)),
            sim_interval_sec=float(data.get("sim_interval_sec", 0.6)),
            language=str(data.get("language", "en")),
            ch1=ChannelConfig(**data["ch1"]) if "ch1" in data else ChannelConfig("Channel 1", 2412.0, -55.0, 5.0),
            ch2=ChannelConfig(**data["ch2"]) if "ch2" in data else ChannelConfig("Channel 2", 2437.0, -58.0, 5.0),
            third_signal=ThirdSignalConfig(**data["third_signal"]) if "third_signal" in data else ThirdSignalConfig(),
            noise=NoiseConfig(**data["noise"]) if "noise" in data else NoiseConfig(),
        )

    def save_json(self, filepath: str) -> None:
        Path(filepath).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, filepath: str) -> "SimulationConfig":
        raw = json.loads(Path(filepath).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


def get_text(lang: str, key: str) -> str:
    """Retrieve localized UI string with English fallback."""
    lang_map = TRANSLATIONS.get(lang, TRANSLATIONS["en"])
    return lang_map.get(key, TRANSLATIONS["en"].get(key, key))