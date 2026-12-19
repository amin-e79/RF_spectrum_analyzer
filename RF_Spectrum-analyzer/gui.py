"""CustomTkinter desktop GUI with background worker threads and embedded Matplotlib plots."""

import threading
from tkinter import filedialog, messagebox
import customtkinter as ctk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from config import (
    SimulationConfig,
    SUPPORTED_WINDOWS,
    SUPPORTED_SIGNAL_TYPES,
    SUPPORTED_NOISE_TYPES,
    get_text,
)
from signal_generator import SignalGenerator
from fft_analyzer import compute_fft_spectrum
from sinr_calculator import evaluate_channel_quality
from visualization import render_all_plots
from report_generator import export_results_csv, export_results_pdf, format_text_report


ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class SpectrumAnalyzerApp(ctk.CTk):
    """Main desktop application window."""

    def __init__(self) -> None:
        super().__init__()
        self.cfg = SimulationConfig()
        self.geometry("1380x880")
        self.minsize(1120, 720)
        self.title(get_text(self.cfg.language, "app_title"))

        self._sim_running = False
        self._sim_after_id = None
        self._worker_busy = False
        self._last_fft = None
        self._last_metrics = None

        self._build_layout()
        self._load_config_into_ui(self.cfg)
        self.trigger_analysis()

    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=0, minsize=360)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Top Control Bar
        self.top_bar = ctk.CTkFrame(self, corner_radius=8)
        self.top_bar.grid(row=0, column=0, columnspan=2, padx=10, pady=(10, 6), sticky="ew")

        self.btn_analyze = ctk.CTkButton(self.top_bar, text="Analyze Signals", command=self.trigger_analysis, width=120)
        self.btn_reset = ctk.CTkButton(self.top_bar, text="Reset", command=self.on_reset, width=85)
        self.btn_add_sig = ctk.CTkButton(self.top_bar, text="Add Signal", command=self.on_add_signal, width=105)
        self.btn_rem_sig = ctk.CTkButton(self.top_bar, text="Remove Signal", command=self.on_remove_signal, width=120)
        self.btn_start_sim = ctk.CTkButton(self.top_bar, text="Start Simulation", command=self.on_start_sim, width=125)
        self.btn_stop_sim = ctk.CTkButton(self.top_bar, text="Stop Simulation", command=self.on_stop_sim, width=120, state="disabled")
        self.btn_save_csv = ctk.CTkButton(self.top_bar, text="Save Results", command=self.on_save_csv, width=110)
        self.btn_export_pdf = ctk.CTkButton(self.top_bar, text="Export PDF", command=self.on_export_pdf, width=100)
        self.btn_load_cfg = ctk.CTkButton(self.top_bar, text="Load Configuration", command=self.on_load_cfg, width=140)
        self.btn_defaults = ctk.CTkButton(self.top_bar, text="Default Parameters", command=self.on_defaults, width=140)

        buttons = [
            self.btn_analyze, self.btn_reset, self.btn_add_sig, self.btn_rem_sig,
            self.btn_start_sim, self.btn_stop_sim, self.btn_save_csv, self.btn_export_pdf,
            self.btn_load_cfg, self.btn_defaults,
        ]
        for idx, btn in enumerate(buttons):
            btn.grid(row=0, column=idx, padx=4, pady=8)

        # Left Panel: Scrollable Input & DSP Controls
        self.input_panel = ctk.CTkScrollableFrame(self, label_text="Input & DSP Parameters", corner_radius=8)
        self.input_panel.grid(row=1, column=0, padx=(10, 6), pady=(0, 10), sticky="nsew")
        self.input_panel.grid_columnconfigure(1, weight=1)

        row_cursor = 0

        # Channel 1
        row_cursor = self._add_section_header("Primary Channel 1", row_cursor)
        self.ch1_name = self._add_labeled_entry("Channel Name", row_cursor); row_cursor += 1
        self.ch1_fc = self._add_labeled_entry("Center Freq (MHz)", row_cursor); row_cursor += 1
        self.ch1_pwr = self._add_labeled_entry("Power (dBm)", row_cursor); row_cursor += 1
        self.ch1_bw = self._add_labeled_entry("Bandwidth (MHz)", row_cursor); row_cursor += 1

        # Channel 2
        row_cursor = self._add_section_header("Primary Channel 2", row_cursor)
        self.ch2_name = self._add_labeled_entry("Channel Name", row_cursor); row_cursor += 1
        self.ch2_fc = self._add_labeled_entry("Center Freq (MHz)", row_cursor); row_cursor += 1
        self.ch2_pwr = self._add_labeled_entry("Power (dBm)", row_cursor); row_cursor += 1
        self.ch2_bw = self._add_labeled_entry("Bandwidth (MHz)", row_cursor); row_cursor += 1

        # Third Signal
        row_cursor = self._add_section_header("Third Signal (Interferer / Test)", row_cursor)
        self.third_enabled_var = ctk.BooleanVar(value=True)
        self.third_chk = ctk.CTkCheckBox(self.input_panel, text="Third Signal Active", variable=self.third_enabled_var)
        self.third_chk.grid(row=row_cursor, column=0, columnspan=2, padx=6, pady=4, sticky="w"); row_cursor += 1

        self.third_type = self._add_labeled_combo("Signal Type", list(SUPPORTED_SIGNAL_TYPES), row_cursor); row_cursor += 1
        self.third_fc = self._add_labeled_entry("Center Freq (MHz)", row_cursor); row_cursor += 1
        self.third_pwr = self._add_labeled_entry("Power (dBm)", row_cursor); row_cursor += 1
        self.third_bw = self._add_labeled_entry("Bandwidth (MHz)", row_cursor); row_cursor += 1

        # Ambient Noise
        row_cursor = self._add_section_header("Ambient Noise", row_cursor)
        self.noise_type = self._add_labeled_combo("Noise Type", list(SUPPORTED_NOISE_TYPES), row_cursor); row_cursor += 1
        self.noise_pwr = self._add_labeled_entry("Noise Power (dBm)", row_cursor); row_cursor += 1
        self.noise_bw = self._add_labeled_entry("Noise BW (MHz)", row_cursor); row_cursor += 1

        # DSP & Simulation Settings
        row_cursor = self._add_section_header("DSP & Simulation Settings", row_cursor)
        self.fs_entry = self._add_labeled_entry("Sample Rate Fs (MHz)", row_cursor); row_cursor += 1
        self.ref_freq_entry = self._add_labeled_entry("Reference Freq (MHz)", row_cursor); row_cursor += 1
        self.num_samples_entry = self._add_labeled_entry("Num Samples (N)", row_cursor); row_cursor += 1
        self.fft_points_entry = self._add_labeled_entry("FFT Points", row_cursor); row_cursor += 1
        self.window_combo = self._add_labeled_combo("FFT Window", list(SUPPORTED_WINDOWS), row_cursor); row_cursor += 1
        self.seed_entry = self._add_labeled_entry("Random Seed", row_cursor); row_cursor += 1
        self.lang_combo = self._add_labeled_combo("UI Language", ["en", "fa"], row_cursor); row_cursor += 1

        # Right Panel: Split between Plots (top) and Results/Report (bottom)
        self.right_container = ctk.CTkFrame(self, corner_radius=8)
        self.right_container.grid(row=1, column=1, padx=(0, 10), pady=(0, 10), sticky="nsew")
        self.right_container.grid_rowconfigure(0, weight=3)
        self.right_container.grid_rowconfigure(1, weight=1)
        self.right_container.grid_columnconfigure(0, weight=1)

        self.plot_frame = ctk.CTkFrame(self.right_container, corner_radius=8)
        self.plot_frame.grid(row=0, column=0, padx=8, pady=(8, 4), sticky="nsew")
        self.plot_frame.grid_rowconfigure(0, weight=1)
        self.plot_frame.grid_columnconfigure(0, weight=1)

        self.figure = Figure(figsize=(8.5, 6.2), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.plot_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        self.results_frame = ctk.CTkFrame(self.right_container, corner_radius=8)
        self.results_frame.grid(row=1, column=0, padx=8, pady=(4, 8), sticky="nsew")
        self.results_frame.grid_rowconfigure(1, weight=1)
        self.results_frame.grid_columnconfigure(0, weight=1)

        self.status_label = ctk.CTkLabel(
            self.results_frame,
            text="Status: Ready",
            anchor="w",
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self.status_label.grid(row=0, column=0, padx=10, pady=(6, 2), sticky="ew")

        self.results_text = ctk.CTkTextbox(self.results_frame, font=ctk.CTkFont(family="Menlo", size=12))
        self.results_text.grid(row=1, column=0, padx=10, pady=(2, 8), sticky="nsew")

    def _add_section_header(self, title: str, row: int) -> int:
        lbl = ctk.CTkLabel(
            self.input_panel,
            text=title,
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#38BDF8",
            anchor="w",
        )
        lbl.grid(row=row, column=0, columnspan=2, padx=6, pady=(10, 2), sticky="w")
        return row + 1

    def _add_labeled_entry(self, label: str, row: int) -> ctk.CTkEntry:
        lbl = ctk.CTkLabel(self.input_panel, text=label, anchor="w", font=ctk.CTkFont(size=12))
        lbl.grid(row=row, column=0, padx=6, pady=3, sticky="w")
        entry = ctk.CTkEntry(self.input_panel, width=150)
        entry.grid(row=row, column=1, padx=6, pady=3, sticky="ew")
        return entry

    def _add_labeled_combo(self, label: str, values: list[str], row: int) -> ctk.CTkComboBox:
        lbl = ctk.CTkLabel(self.input_panel, text=label, anchor="w", font=ctk.CTkFont(size=12))
        lbl.grid(row=row, column=0, padx=6, pady=3, sticky="w")
        combo = ctk.CTkComboBox(self.input_panel, values=values, width=150)
        combo.grid(row=row, column=1, padx=6, pady=3, sticky="ew")
        return combo

    def _set_entry_value(self, entry: ctk.CTkEntry, val: object) -> None:
        entry.delete(0, "end")
        entry.insert(0, str(val))

    def _load_config_into_ui(self, cfg: SimulationConfig) -> None:
        self._set_entry_value(self.ch1_name, cfg.ch1.name)
        self._set_entry_value(self.ch1_fc, cfg.ch1.center_freq_mhz)
        self._set_entry_value(self.ch1_pwr, cfg.ch1.power_dbm)
        self._set_entry_value(self.ch1_bw, cfg.ch1.bandwidth_mhz)

        self._set_entry_value(self.ch2_name, cfg.ch2.name)
        self._set_entry_value(self.ch2_fc, cfg.ch2.center_freq_mhz)
        self._set_entry_value(self.ch2_pwr, cfg.ch2.power_dbm)
        self._set_entry_value(self.ch2_bw, cfg.ch2.bandwidth_mhz)

        self.third_enabled_var.set(cfg.third_signal.enabled)
        self.third_type.set(cfg.third_signal.signal_type)
        self._set_entry_value(self.third_fc, cfg.third_signal.center_freq_mhz)
        self._set_entry_value(self.third_pwr, cfg.third_signal.power_dbm)
        self._set_entry_value(self.third_bw, cfg.third_signal.bandwidth_mhz)

        self.noise_type.set(cfg.noise.noise_type)
        self._set_entry_value(self.noise_pwr, cfg.noise.power_dbm)
        self._set_entry_value(self.noise_bw, cfg.noise.bandwidth_mhz)

        self._set_entry_value(self.fs_entry, cfg.sample_rate_mhz)
        self._set_entry_value(self.ref_freq_entry, cfg.ref_freq_mhz)
        self._set_entry_value(self.num_samples_entry, cfg.num_samples)
        self._set_entry_value(self.fft_points_entry, cfg.fft_points)
        self.window_combo.set(cfg.window_type)
        self._set_entry_value(self.seed_entry, cfg.seed)
        self.lang_combo.set(cfg.language)
        self._apply_language(cfg.language)

    def _apply_language(self, lang: str) -> None:
        self.title(get_text(lang, "app_title"))
        self.btn_analyze.configure(text=get_text(lang, "analyze"))
        self.btn_reset.configure(text=get_text(lang, "reset"))
        self.btn_add_sig.configure(text=get_text(lang, "add_signal"))
        self.btn_rem_sig.configure(text=get_text(lang, "remove_signal"))
        self.btn_start_sim.configure(text=get_text(lang, "start_sim"))
        self.btn_stop_sim.configure(text=get_text(lang, "stop_sim"))
        self.btn_save_csv.configure(text=get_text(lang, "save_results"))
        self.btn_export_pdf.configure(text=get_text(lang, "export_pdf"))
        self.btn_load_cfg.configure(text=get_text(lang, "load_config"))
        self.btn_defaults.configure(text=get_text(lang, "default_params"))

    def _read_config_from_ui(self) -> SimulationConfig:
        try:
            cfg = SimulationConfig(
                sample_rate_mhz=float(self.fs_entry.get()),
                ref_freq_mhz=float(self.ref_freq_entry.get()),
                num_samples=int(float(self.num_samples_entry.get())),
                fft_points=int(float(self.fft_points_entry.get())),
                window_type=self.window_combo.get().strip(),
                seed=int(float(self.seed_entry.get())),
                sim_interval_sec=self.cfg.sim_interval_sec,
                language=self.lang_combo.get().strip(),
            )
            cfg.ch1.name = self.ch1_name.get().strip() or "Channel 1"
            cfg.ch1.center_freq_mhz = float(self.ch1_fc.get())
            cfg.ch1.power_dbm = float(self.ch1_pwr.get())
            cfg.ch1.bandwidth_mhz = float(self.ch1_bw.get())

            cfg.ch2.name = self.ch2_name.get().strip() or "Channel 2"
            cfg.ch2.center_freq_mhz = float(self.ch2_fc.get())
            cfg.ch2.power_dbm = float(self.ch2_pwr.get())
            cfg.ch2.bandwidth_mhz = float(self.ch2_bw.get())

            cfg.third_signal.enabled = bool(self.third_enabled_var.get())
            cfg.third_signal.signal_type = self.third_type.get().strip()
            cfg.third_signal.center_freq_mhz = float(self.third_fc.get())
            cfg.third_signal.power_dbm = float(self.third_pwr.get())
            cfg.third_signal.bandwidth_mhz = float(self.third_bw.get())

            cfg.noise.noise_type = self.noise_type.get().strip()
            cfg.noise.power_dbm = float(self.noise_pwr.get())
            cfg.noise.bandwidth_mhz = float(self.noise_bw.get())

            gen = SignalGenerator(cfg)
            gen.validate_config()
            return cfg
        except ValueError as exc:
            raise ValueError(f"Invalid parameter input: {exc}") from exc

    def trigger_analysis(self, seed_override: int | None = None) -> None:
        """Validate inputs and dispatch DSP + quality calculations to a background thread."""
        if self._worker_busy:
            return
        try:
            cfg = self._read_config_from_ui()
        except ValueError as exc:
            self.status_label.configure(text=f"Status: Input Error - {exc}")
            messagebox.showerror("Input Validation Error", str(exc))
            return

        self.cfg = cfg
        self._apply_language(cfg.language)
        self._worker_busy = True
        self.status_label.configure(text="Status: Computing FFT & SINR...")

        worker = threading.Thread(
            target=self._run_analysis_worker,
            args=(cfg, seed_override),
            daemon=True,
        )
        worker.start()

    def _run_analysis_worker(self, cfg: SimulationConfig, seed_override: int | None) -> None:
        try:
            gen = SignalGenerator(cfg)
            signals = gen.generate(seed_override=seed_override)
            fft_res = compute_fft_spectrum(
                signal_bb=signals.composite_bb,
                sample_rate_hz=signals.sample_rate_hz,
                ref_freq_hz=signals.ref_freq_hz,
                fft_points=cfg.fft_points,
                window_type=cfg.window_type,
            )
            m1 = evaluate_channel_quality(
                cfg=cfg,
                ch_name=cfg.ch1.name,
                ch_center_mhz=cfg.ch1.center_freq_mhz,
                ch_power_dbm=cfg.ch1.power_dbm,
                ch_bw_mhz=cfg.ch1.bandwidth_mhz,
            )
            m2 = evaluate_channel_quality(
                cfg=cfg,
                ch_name=cfg.ch2.name,
                ch_center_mhz=cfg.ch2.center_freq_mhz,
                ch_power_dbm=cfg.ch2.power_dbm,
                ch_bw_mhz=cfg.ch2.bandwidth_mhz,
            )
            metrics_list = [m1, m2]
            report_str = format_text_report(cfg, fft_res, metrics_list)
            self.after(0, self._on_analysis_complete, cfg, fft_res, metrics_list, report_str, None)
        except Exception as exc:
            self.after(0, self._on_analysis_complete, cfg, None, None, "", str(exc))

    def _on_analysis_complete(
        self,
        cfg: SimulationConfig,
        fft_res,
        metrics_list,
        report_str: str,
        error_msg: str | None,
    ) -> None:
        self._worker_busy = False
        if error_msg:
            self.status_label.configure(text=f"Status: Error - {error_msg}")
            messagebox.showerror("Analysis Error", error_msg)
            return

        self._last_fft = fft_res
        self._last_metrics = metrics_list

        render_all_plots(self.figure, cfg, fft_res, metrics_list)
        self.canvas.draw_idle()

        self.results_text.delete("1.0", "end")
        self.results_text.insert("1.0", report_str)
        self.status_label.configure(
            text=f"Status: Analysis Complete | Delta f = {fft_res.freq_resolution_mhz:.4f} MHz | Noise Floor = {fft_res.noise_floor_dbm:.1f} dBm"
        )

    def on_add_signal(self) -> None:
        self.third_enabled_var.set(True)
        self.trigger_analysis()

    def on_remove_signal(self) -> None:
        self.third_enabled_var.set(False)
        self.trigger_analysis()

    def on_defaults(self) -> None:
        self.on_stop_sim()
        self.cfg = SimulationConfig()
        self._load_config_into_ui(self.cfg)
        self.trigger_analysis()

    def on_reset(self) -> None:
        self.on_defaults()

    def on_start_sim(self) -> None:
        if self._sim_running:
            return
        try:
            self.cfg = self._read_config_from_ui()
        except ValueError as exc:
            messagebox.showerror("Input Validation Error", str(exc))
            return

        self._sim_running = True
        self.btn_start_sim.configure(state="disabled")
        self.btn_stop_sim.configure(state="normal")
        self._sim_tick(step=0)

    def _sim_tick(self, step: int) -> None:
        if not self._sim_running:
            return
        self.trigger_analysis(seed_override=self.cfg.seed + step)
        delay_ms = max(250, int(self.cfg.sim_interval_sec * 1000))
        self._sim_after_id = self.after(delay_ms, lambda: self._sim_tick(step + 1))

    def on_stop_sim(self) -> None:
        self._sim_running = False
        if self._sim_after_id is not None:
            self.after_cancel(self._sim_after_id)
            self._sim_after_id = None
        self.btn_start_sim.configure(state="normal")
        self.btn_stop_sim.configure(state="disabled")

    def on_save_csv(self) -> None:
        if self._last_fft is None or self._last_metrics is None:
            messagebox.showwarning("No Results", "Run Analyze Signals before saving results.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV Files", "*.csv")],
            initialfile="rf_analysis_results.csv",
        )
        if not path:
            return
        try:
            export_results_csv(path, self.cfg, self._last_fft, self._last_metrics)
            messagebox.showinfo("Saved", f"CSV results saved to:\n{path}")
        except Exception as exc:
            messagebox.showerror("Export Error", str(exc))

    def on_export_pdf(self) -> None:
        if self._last_fft is None or self._last_metrics is None:
            messagebox.showwarning("No Results", "Run Analyze Signals before exporting PDF.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF Files", "*.pdf")],
            initialfile="rf_analysis_report.pdf",
        )
        if not path:
            return
        try:
            export_results_pdf(path, self.cfg, self._last_fft, self._last_metrics)
            messagebox.showinfo("Exported", f"PDF report saved to:\n{path}")
        except Exception as exc:
            messagebox.showerror("PDF Export Error", str(exc))

    def on_load_cfg(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("JSON Configuration", "*.json")])
        if not path:
            return
        try:
            loaded = SimulationConfig.load_json(path)
            gen = SignalGenerator(loaded)
            gen.validate_config()
            self.cfg = loaded
            self._load_config_into_ui(self.cfg)
            self.trigger_analysis()
        except Exception as exc:
            messagebox.showerror("Load Error", f"Failed to load configuration:\n{exc}")