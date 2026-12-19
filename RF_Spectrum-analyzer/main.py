"""Application entry point for RF Spectrum Analyzer & Interference Detection System."""

from gui import SpectrumAnalyzerApp


def main() -> None:
    app = SpectrumAnalyzerApp()
    app.mainloop()


if __name__ == "__main__":
    main()