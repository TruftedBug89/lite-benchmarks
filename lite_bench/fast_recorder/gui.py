"""Fast Benchmark Recorder — Modern Dark-Themed GUI.

Built with standard library Tkinter so it runs out-of-the-box on both
Windows and Raspberry Pi with minimal CPU/RAM usage.
Features dual-stream visualizer panes (stream of thinking & response),
live tok/s metrics, persistent session storage, and 1-click Judge & Confirm.
"""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any

from ..config import Config, ModelConfig, load_config
from .feeder import BenchmarkFeeder
from .model_discovery import discover_lm_studio_models
from .recorder_engine import FastRecorderCallbacks, FastRecorderEngine
from .session_store import (
    RecordedQuestion,
    RecordingSession,
    delete_session,
    list_sessions,
    load_session,
)

# Dark theme palette matching web/visualizer.html
COLOR_BG = "#0a0e17"
COLOR_PANEL = "#0d1320"
COLOR_PANEL_ALT = "#131b2e"
COLOR_BORDER = "#222f46"
COLOR_TEXT = "#e8edf4"
COLOR_TEXT_DIM = "#7d8ba1"
COLOR_ACCENT = "#6366f1"
COLOR_VIOLET = "#a78bfa"
COLOR_CYAN = "#06b6d4"
COLOR_GREEN = "#10b981"
COLOR_AMBER = "#f59e0b"
COLOR_ROSE = "#f43f5e"

FONT_FAMILY_UI = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"
FONT_FAMILY_MONO = "Consolas" if sys.platform == "win32" else "DejaVu Sans Mono"


class FastRecorderGUI:
    """Tkinter Application for fast benchmark recording and visualizer."""

    def __init__(self, root: tk.Tk, config_path: str = "config.yaml"):
        self.root = root
        self.config_path = config_path
        self.root.title("Lite-Bench Fast Recorder & Live Visualizer")
        self.root.geometry("1180x820")
        self.root.minsize(860, 600)
        self.root.configure(bg=COLOR_BG)

        # Load configurations
        self.config: Config = load_config(config_path)
        self.available_models: list[ModelConfig] = self._load_models()
        self.available_benchmarks: list[str] = sorted(self.config.benchmarks.keys())

        # Multi-worker streaming buffers
        self.worker_buffers: dict[int, dict[str, str]] = {
            1: {"think": "", "resp": "", "q_info": "", "prompt": ""},
            2: {"think": "", "resp": "", "q_info": "", "prompt": ""},
            3: {"think": "", "resp": "", "q_info": "", "prompt": ""},
            4: {"think": "", "resp": "", "q_info": "", "prompt": ""},
        }
        self.current_view_worker: int = 1
        self.worker_btn_map: dict[int, tk.Button] = {}

        # State
        self.active_engine: FastRecorderEngine | None = None
        self.active_session: RecordingSession | None = None
        self.selected_session: RecordingSession | None = None
        self.feeder = BenchmarkFeeder(self.config)

        self._ui_queue: queue.Queue = queue.Queue()
        self._current_q_tokens = {"in": 0, "out": 0, "think": 0}
        self._current_q_start_time = 0.0

        self._apply_styles()
        self._build_layout()
        self._start_queue_consumer()

        # Handle clean exit
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _load_models(self) -> list[ModelConfig]:
        """Load models from config.yaml and custom_models.json."""
        models: list[ModelConfig] = list(self.config.models)

        # Look for local custom_models.json if exists
        custom_path = Path("custom_models.json")
        if custom_path.is_file():
            try:
                with open(custom_path, encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, list):
                    for item in raw:
                        if isinstance(item, dict) and "id" in item and "name" in item:
                            if not any(m.id == item["id"] for m in models):
                                models.append(
                                    ModelConfig(
                                        id=item["id"],
                                        name=item["name"],
                                        thinking_effort=item.get("thinking_effort", "max"),
                                        max_tokens=item.get("max_tokens", 16384),
                                        api_base=item.get("api_base"),
                                        api_key_env=item.get("api_key_env"),
                                        quantization=item.get("quantization"),
                                        kv_quant=item.get("kv_quant"),
                                        flash_attention=item.get("flash_attention"),
                                        extra_params=item.get("extra_params", {}),
                                    )
                                )
            except Exception:
                pass

        # Auto-discover all LM Studio models installed/served locally
        try:
            lm_models = discover_lm_studio_models()
            for lmm in lm_models:
                if not any(m.id == lmm.id for m in models):
                    models.append(lmm)
        except Exception:
            pass

        # Fallback local models if none loaded
        if not models:
            models.append(
                ModelConfig(
                    id="lm_studio/local-model",
                    name="Local LM Studio (localhost:1234)",
                    thinking_effort="max",
                    api_base="http://localhost:1234/v1",
                )
            )
        return models

    def _on_refresh_models(self) -> None:
        """Re-scan models from LM Studio, custom_models.json, and config.yaml."""
        self.available_models = self._load_models()
        self.model_names = [f"{m.name} ({m.id})" for m in self.available_models]
        current_sel = self.model_var.get()
        self.model_cb["values"] = self.model_names
        if current_sel in self.model_names:
            self.model_var.set(current_sel)
        elif self.model_names:
            self.model_var.set(self.model_names[0])
        self.status_chip.config(text=f"● {len(self.available_models)} MODELS", fg=COLOR_GREEN)

    def _apply_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")

        # Base Frame & Panel styles
        style.configure("TFrame", background=COLOR_BG)
        style.configure("Panel.TFrame", background=COLOR_PANEL)
        style.configure("Header.TFrame", background=COLOR_PANEL_ALT)

        # Labels
        style.configure("TLabel", background=COLOR_BG, foreground=COLOR_TEXT, font=(FONT_FAMILY_UI, 9))
        style.configure("Panel.TLabel", background=COLOR_PANEL, foreground=COLOR_TEXT, font=(FONT_FAMILY_UI, 9))
        style.configure("Dim.TLabel", background=COLOR_PANEL, foreground=COLOR_TEXT_DIM, font=(FONT_FAMILY_UI, 8))
        style.configure("Title.TLabel", background=COLOR_PANEL_ALT, foreground=COLOR_ACCENT, font=(FONT_FAMILY_UI, 11, "bold"))
        style.configure("Badge.TLabel", background=COLOR_PANEL_ALT, foreground=COLOR_GREEN, font=(FONT_FAMILY_MONO, 8, "bold"))

        # Buttons
        style.configure(
            "Primary.TButton",
            background=COLOR_GREEN,
            foreground="#ffffff",
            font=(FONT_FAMILY_UI, 9, "bold"),
            borderwidth=0,
            padding=5,
        )
        style.map("Primary.TButton", background=[("active", "#059669"), ("disabled", "#334155")])

        style.configure(
            "Stop.TButton",
            background=COLOR_ROSE,
            foreground="#ffffff",
            font=(FONT_FAMILY_UI, 9, "bold"),
            borderwidth=0,
            padding=5,
        )
        style.map("Stop.TButton", background=[("active", "#e11d48"), ("disabled", "#334155")])

        style.configure(
            "Judge.TButton",
            background=COLOR_ACCENT,
            foreground="#ffffff",
            font=(FONT_FAMILY_UI, 9, "bold"),
            borderwidth=0,
            padding=5,
        )
        style.map("Judge.TButton", background=[("active", "#4f46e5"), ("disabled", "#334155")])

        style.configure(
            "Action.TButton",
            background=COLOR_PANEL_ALT,
            foreground=COLOR_TEXT,
            font=(FONT_FAMILY_UI, 8),
            borderwidth=1,
            padding=4,
        )
        style.map("Action.TButton", background=[("active", "#1e293b")])

        # Combobox - force black text on clean white dropdowns (entry + popdown list)
        style.configure(
            "TCombobox",
            fieldbackground="#ffffff",
            background="#e2e8f0",
            foreground="#000000",
            selectbackground="#6366f1",
            selectforeground="#ffffff",
            font=(FONT_FAMILY_UI, 9),
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", "#ffffff"), ("disabled", "#f1f5f9")],
            foreground=[("readonly", "#000000"), ("disabled", "#94a3b8")],
            background=[("readonly", "#ffffff"), ("active", "#cbd5e1")],
            selectbackground=[("readonly", "#6366f1")],
            selectforeground=[("readonly", "#ffffff")],
        )

        # Configure popdown listbox menu for all comboboxes
        self.root.option_add("*TCombobox*Listbox.background", "#ffffff")
        self.root.option_add("*TCombobox*Listbox.foreground", "#000000")
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#6366f1")
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
        self.root.option_add("*TCombobox*Listbox.font", (FONT_FAMILY_UI, 9))

        # Notebook (tabs)
        style.configure("TNotebook", background=COLOR_PANEL, borderwidth=0)
        style.configure("TNotebook.Tab", background=COLOR_PANEL_ALT, foreground=COLOR_TEXT_DIM, padding=[10, 4])
        style.map("TNotebook.Tab", background=[("selected", COLOR_PANEL)], foreground=[("selected", COLOR_TEXT)])

        # Treeview (table)
        style.configure(
            "Treeview",
            background=COLOR_PANEL,
            foreground=COLOR_TEXT,
            fieldbackground=COLOR_PANEL,
            rowheight=22,
            font=(FONT_FAMILY_MONO, 8),
            borderwidth=0,
        )
        style.configure("Treeview.Heading", background=COLOR_PANEL_ALT, foreground=COLOR_TEXT_DIM, font=(FONT_FAMILY_UI, 8, "bold"))
        style.map("Treeview", background=[("selected", COLOR_ACCENT)], foreground=[("selected", "#ffffff")])

        # Progressbar
        style.configure("Horizontal.TProgressbar", troughcolor=COLOR_PANEL, background=COLOR_ACCENT, borderwidth=0)

    def _build_layout(self) -> None:
        # Top Header & Controls Bar
        header_frame = ttk.Frame(self.root, style="Header.TFrame", padding=(10, 8))
        header_frame.pack(fill=tk.X, side=tk.TOP)

        # Row 1: Logo & Title
        title_box = ttk.Frame(header_frame, style="Header.TFrame")
        title_box.pack(fill=tk.X, side=tk.TOP, pady=(0, 6))

        title_lbl = ttk.Label(title_box, text="⚡ LITE-BENCH FAST RECORDER", style="Title.TLabel")
        title_lbl.pack(side=tk.LEFT)

        self.status_chip = tk.Label(
            title_box,
            text="● IDLE",
            bg="#1e293b",
            fg=COLOR_TEXT_DIM,
            font=(FONT_FAMILY_UI, 8, "bold"),
            padx=8,
            pady=2,
            relief=tk.FLAT,
        )
        self.status_chip.pack(side=tk.LEFT, padx=12)

        self.session_badge = ttk.Label(title_box, text="No Active Session", style="Dim.TLabel")
        self.session_badge.pack(side=tk.RIGHT)

        # Row 2: Model, Benchmark, Questions Limit & Action Buttons
        controls_box = ttk.Frame(header_frame, style="Header.TFrame")
        controls_box.pack(fill=tk.X, side=tk.TOP)

        # Model selector
        ttk.Label(controls_box, text="Model:", style="Panel.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.model_names = [f"{m.name} ({m.id})" for m in self.available_models]
        self.model_var = tk.StringVar(value=self.model_names[0] if self.model_names else "")
        self.model_cb = ttk.Combobox(controls_box, textvariable=self.model_var, values=self.model_names, width=32, state="readonly")
        self.model_cb.pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(controls_box, text="🔄", width=3, style="Action.TButton", command=self._on_refresh_models).pack(side=tk.LEFT, padx=(0, 8))

        # Benchmark selector
        ttk.Label(controls_box, text="Bench:", style="Panel.TLabel").pack(side=tk.LEFT, padx=(2, 4))
        self.bench_choices = ["All Enabled"] + self.available_benchmarks
        self.bench_var = tk.StringVar(value="math_500" if "math_500" in self.available_benchmarks else self.bench_choices[0])
        self.bench_cb = ttk.Combobox(controls_box, textvariable=self.bench_var, values=self.bench_choices, width=15, state="readonly")
        self.bench_cb.pack(side=tk.LEFT, padx=(0, 8))

        # Sample Limit selector
        ttk.Label(controls_box, text="Count:", style="Panel.TLabel").pack(side=tk.LEFT, padx=(2, 4))
        self.limit_choices = ["All", "50", "25", "10", "5", "2", "1"]
        self.limit_var = tk.StringVar(value="50")
        self.limit_cb = ttk.Combobox(controls_box, textvariable=self.limit_var, values=self.limit_choices, width=5, state="readonly")
        self.limit_cb.pack(side=tk.LEFT, padx=(0, 8))

        # Workers selector (concurrency)
        ttk.Label(controls_box, text="Workers:", style="Panel.TLabel").pack(side=tk.LEFT, padx=(2, 4))
        self.workers_var = tk.StringVar(value="2")
        self.workers_cb = ttk.Combobox(controls_box, textvariable=self.workers_var, values=["1", "2", "4"], width=3, state="readonly")
        self.workers_cb.pack(side=tk.LEFT, padx=(0, 8))

        # Resume Checkbox (enabled by default)
        self.resume_var = tk.BooleanVar(value=True)
        self.chk_resume = tk.Checkbutton(
            controls_box,
            text="Resume / Skip Done",
            variable=self.resume_var,
            bg=COLOR_PANEL_ALT,
            fg=COLOR_TEXT,
            selectcolor=COLOR_PANEL,
            activebackground=COLOR_PANEL_ALT,
            activeforeground=COLOR_TEXT,
            font=(FONT_FAMILY_UI, 8, "bold"),
        )
        self.chk_resume.pack(side=tk.LEFT, padx=(0, 8))

        # Action Buttons
        self.btn_start = ttk.Button(controls_box, text="▶ Start / Continue", style="Primary.TButton", command=self._on_start_recording)
        self.btn_start.pack(side=tk.LEFT, padx=3)

        self.btn_stop = ttk.Button(controls_box, text="⏹ Stop", style="Stop.TButton", command=self._on_stop_recording, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=3)

        self.btn_judge = ttk.Button(controls_box, text="⚖ Judge & Confirm", style="Judge.TButton", command=self._on_judge_and_confirm)
        self.btn_judge.pack(side=tk.LEFT, padx=3)

        self.btn_custom_model = ttk.Button(controls_box, text="⚙ Custom Model", style="Action.TButton", command=self._on_custom_model_dialog)
        self.btn_custom_model.pack(side=tk.LEFT, padx=3)

        self.btn_refresh = ttk.Button(controls_box, text="🔄 Refresh Sessions", style="Action.TButton", command=self._refresh_sessions_list)
        self.btn_refresh.pack(side=tk.RIGHT, padx=2)

        # Telemetry & Progress Strip
        telemetry_frame = tk.Frame(self.root, bg=COLOR_PANEL, height=28, pady=4, padx=10)
        telemetry_frame.pack(fill=tk.X, side=tk.TOP)

        self.telemetry_progress_lbl = tk.Label(telemetry_frame, text="Ready", bg=COLOR_PANEL, fg=COLOR_TEXT, font=(FONT_FAMILY_UI, 8, "bold"))
        self.telemetry_progress_lbl.pack(side=tk.LEFT)

        self.telemetry_tps_lbl = tk.Label(telemetry_frame, text="tok/s: 0.0", bg=COLOR_PANEL, fg=COLOR_CYAN, font=(FONT_FAMILY_MONO, 8))
        self.telemetry_tps_lbl.pack(side=tk.LEFT, padx=12)

        self.telemetry_tokens_lbl = tk.Label(telemetry_frame, text="Think: 0 | Out: 0", bg=COLOR_PANEL, fg=COLOR_VIOLET, font=(FONT_FAMILY_MONO, 8))
        self.telemetry_tokens_lbl.pack(side=tk.LEFT, padx=6)

        self.telemetry_time_lbl = tk.Label(telemetry_frame, text="Time: 0.0s", bg=COLOR_PANEL, fg=COLOR_TEXT_DIM, font=(FONT_FAMILY_MONO, 8))
        self.telemetry_time_lbl.pack(side=tk.LEFT, padx=10)

        # Progress bar
        self.progress_bar = ttk.Progressbar(telemetry_frame, style="Horizontal.TProgressbar", length=180, mode="determinate")
        self.progress_bar.pack(side=tk.RIGHT, padx=4)

        # Main Panes: Split between Visualizer (Left 65%) and Inspector/Tabs (Right 35%)
        paned = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, bg=COLOR_BORDER, bd=1, sashwidth=4, sashrelief=tk.FLAT)
        paned.pack(fill=tk.BOTH, expand=True)

        # Left Container: Dual Stream Panes (Stream of Thinking + Stream of Response)
        streams_container = tk.PanedWindow(paned, orient=tk.VERTICAL, bg=COLOR_BORDER, bd=1, sashwidth=4, sashrelief=tk.FLAT)
        paned.add(streams_container, minsize=450, stretch="always")

        # 1. Thinking Pane
        thinking_box = tk.Frame(streams_container, bg=COLOR_PANEL)
        streams_container.add(thinking_box, minsize=180, stretch="always")

        thinking_header = tk.Frame(thinking_box, bg=COLOR_PANEL, height=24, padx=8, pady=3)
        thinking_header.pack(fill=tk.X, side=tk.TOP)

        tk.Label(thinking_header, text="🧠 STREAM OF THINKING", bg=COLOR_PANEL, fg=COLOR_VIOLET, font=(FONT_FAMILY_UI, 8, "bold")).pack(side=tk.LEFT)

        # Worker Switcher Bar
        w_bar = tk.Frame(thinking_header, bg=COLOR_PANEL)
        w_bar.pack(side=tk.LEFT, padx=12)
        tk.Label(w_bar, text="View:", bg=COLOR_PANEL, fg=COLOR_TEXT_DIM, font=(FONT_FAMILY_UI, 8)).pack(side=tk.LEFT, padx=(0, 4))
        for wid in (1, 2, 3, 4):
            btn = tk.Button(
                w_bar,
                text=f"W{wid}",
                bg=COLOR_ACCENT if wid == 1 else COLOR_PANEL_ALT,
                fg="#ffffff" if wid == 1 else COLOR_TEXT_DIM,
                font=(FONT_FAMILY_UI, 8, "bold"),
                relief=tk.FLAT,
                padx=5,
                pady=0,
                command=lambda w=wid: self._switch_worker_view(w),
            )
            btn.pack(side=tk.LEFT, padx=2)
            self.worker_btn_map[wid] = btn

        self.thinking_count_lbl = tk.Label(thinking_header, text="0 chars", bg=COLOR_PANEL, fg=COLOR_TEXT_DIM, font=(FONT_FAMILY_MONO, 8))
        self.thinking_count_lbl.pack(side=tk.RIGHT)

        self.thinking_text = tk.Text(
            thinking_box,
            bg=COLOR_BG,
            fg=COLOR_VIOLET,
            insertbackground=COLOR_VIOLET,
            font=(FONT_FAMILY_MONO, 9),
            wrap=tk.WORD,
            padx=8,
            pady=6,
            relief=tk.FLAT,
            bd=0,
        )
        self.thinking_scroll = ttk.Scrollbar(thinking_box, command=self.thinking_text.yview)
        self.thinking_text.configure(yscrollcommand=self.thinking_scroll.set)
        self.thinking_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.thinking_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # 2. Response Pane
        response_box = tk.Frame(streams_container, bg=COLOR_PANEL)
        streams_container.add(response_box, minsize=180, stretch="always")

        response_header = tk.Frame(response_box, bg=COLOR_PANEL, height=22, padx=8, pady=3)
        response_header.pack(fill=tk.X, side=tk.TOP)

        tk.Label(response_header, text="💬 STREAM OF RESPONSE / ANSWER", bg=COLOR_PANEL, fg=COLOR_CYAN, font=(FONT_FAMILY_UI, 8, "bold")).pack(side=tk.LEFT)
        self.response_count_lbl = tk.Label(response_header, text="0 chars", bg=COLOR_PANEL, fg=COLOR_TEXT_DIM, font=(FONT_FAMILY_MONO, 8))
        self.response_count_lbl.pack(side=tk.RIGHT)

        self.response_text = tk.Text(
            response_box,
            bg=COLOR_BG,
            fg=COLOR_TEXT,
            insertbackground=COLOR_CYAN,
            font=(FONT_FAMILY_MONO, 9),
            wrap=tk.WORD,
            padx=8,
            pady=6,
            relief=tk.FLAT,
            bd=0,
        )
        self.response_scroll = ttk.Scrollbar(response_box, command=self.response_text.yview)
        self.response_text.configure(yscrollcommand=self.response_scroll.set)
        self.response_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.response_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Right Container: Inspector & Tabs (Prompt, Question History, Past Sessions)
        inspector_frame = tk.Frame(paned, bg=COLOR_PANEL)
        paned.add(inspector_frame, minsize=360, stretch="never")

        self.notebook = ttk.Notebook(inspector_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)

        # Tab 1: Current Prompt & Target
        self.tab_prompt = tk.Frame(self.notebook, bg=COLOR_PANEL)
        self.notebook.add(self.tab_prompt, text="Question & Prompt")

        tk.Label(self.tab_prompt, text="CURRENT QUESTION PROMPT", bg=COLOR_PANEL, fg=COLOR_ACCENT, font=(FONT_FAMILY_UI, 8, "bold")).pack(anchor=tk.W, padx=6, pady=(6, 2))
        self.prompt_text = tk.Text(self.tab_prompt, bg=COLOR_BG, fg=COLOR_TEXT, font=(FONT_FAMILY_MONO, 8), wrap=tk.WORD, height=14, padx=6, pady=4, relief=tk.FLAT)
        self.prompt_text.pack(fill=tk.BOTH, expand=True, padx=4, pady=2)

        tk.Label(self.tab_prompt, text="EXPECTED / GROUND TRUTH (FOR JUDGING)", bg=COLOR_PANEL, fg=COLOR_AMBER, font=(FONT_FAMILY_UI, 8, "bold")).pack(anchor=tk.W, padx=6, pady=(6, 2))
        self.target_text = tk.Text(self.tab_prompt, bg=COLOR_BG, fg=COLOR_AMBER, font=(FONT_FAMILY_MONO, 8), wrap=tk.WORD, height=5, padx=6, pady=4, relief=tk.FLAT)
        self.target_text.pack(fill=tk.X, padx=4, pady=(2, 6))

        # Tab 2: Recorded Questions List
        self.tab_questions = tk.Frame(self.notebook, bg=COLOR_PANEL)
        self.notebook.add(self.tab_questions, text="Session Questions")

        cols = ("qi", "bench", "think_tok", "out_tok", "tps", "score", "status")
        self.tree_questions = ttk.Treeview(self.tab_questions, columns=cols, show="headings", height=12)
        self.tree_questions.heading("qi", text="Q#")
        self.tree_questions.heading("bench", text="Bench")
        self.tree_questions.heading("think_tok", text="Think")
        self.tree_questions.heading("out_tok", text="Out")
        self.tree_questions.heading("tps", text="Tok/s")
        self.tree_questions.heading("score", text="Score")
        self.tree_questions.heading("status", text="Status")

        self.tree_questions.column("qi", width=34, anchor="center")
        self.tree_questions.column("bench", width=75)
        self.tree_questions.column("think_tok", width=48, anchor="e")
        self.tree_questions.column("out_tok", width=42, anchor="e")
        self.tree_questions.column("tps", width=45, anchor="e")
        self.tree_questions.column("score", width=45, anchor="center")
        self.tree_questions.column("status", width=65, anchor="center")

        tree_scroll = ttk.Scrollbar(self.tab_questions, orient=tk.VERTICAL, command=self.tree_questions.yview)
        self.tree_questions.configure(yscrollcommand=tree_scroll.set)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree_questions.pack(fill=tk.BOTH, expand=True)
        self.tree_questions.bind("<<TreeviewSelect>>", self._on_select_question_record)

        # Tab 3: Saved Sessions Manager
        self.tab_sessions = tk.Frame(self.notebook, bg=COLOR_PANEL)
        self.notebook.add(self.tab_sessions, text="Saved Sessions")

        s_cols = ("id", "model", "bench", "recs", "status")
        self.tree_sessions = ttk.Treeview(self.tab_sessions, columns=s_cols, show="headings", height=10)
        self.tree_sessions.heading("id", text="Session ID")
        self.tree_sessions.heading("model", text="Model")
        self.tree_sessions.heading("bench", text="Benchmarks")
        self.tree_sessions.heading("recs", text="Count")
        self.tree_sessions.heading("status", text="Status")

        self.tree_sessions.column("id", width=120)
        self.tree_sessions.column("model", width=90)
        self.tree_sessions.column("bench", width=70)
        self.tree_sessions.column("recs", width=45, anchor="center")
        self.tree_sessions.column("status", width=60, anchor="center")

        sess_scroll = ttk.Scrollbar(self.tab_sessions, orient=tk.VERTICAL, command=self.tree_sessions.yview)
        self.tree_sessions.configure(yscrollcommand=sess_scroll.set)
        sess_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree_sessions.pack(fill=tk.BOTH, expand=True)
        self.tree_sessions.bind("<<TreeviewSelect>>", self._on_select_saved_session)

        sess_btn_box = tk.Frame(self.tab_sessions, bg=COLOR_PANEL, pady=4)
        sess_btn_box.pack(fill=tk.X, side=tk.BOTTOM)
        ttk.Button(sess_btn_box, text="▶ Resume Selected Session", style="Primary.TButton", command=self._on_resume_selected_session).pack(side=tk.LEFT, padx=3)
        ttk.Button(sess_btn_box, text="Load / Inspect Session", style="Action.TButton", command=self._on_load_selected_session).pack(side=tk.LEFT, padx=3)
        ttk.Button(sess_btn_box, text="Delete Session", style="Action.TButton", command=self._on_delete_selected_session).pack(side=tk.RIGHT, padx=3)

        self._refresh_sessions_list()

    def _start_queue_consumer(self) -> None:
        """Poll the thread-safe queue and update UI elements."""
        try:
            while not self._ui_queue.empty():
                msg_type, data = self._ui_queue.get_nowait()
                self._dispatch_ui_event(msg_type, data)
        except Exception:
            pass
        finally:
            self.root.after(40, self._start_queue_consumer)

    def _switch_worker_view(self, w_id: int) -> None:
        """Switch the live stream view to display a specific worker's text streams."""
        self.current_view_worker = w_id
        for wid, btn in self.worker_btn_map.items():
            if wid == w_id:
                btn.config(bg=COLOR_ACCENT, fg="#ffffff")
            else:
                btn.config(bg=COLOR_PANEL_ALT, fg=COLOR_TEXT_DIM)

        buf = self.worker_buffers.get(w_id, {"think": "", "resp": "", "q_info": "", "prompt": ""})
        self.thinking_text.delete("1.0", tk.END)
        self.thinking_text.insert(tk.END, buf.get("think", ""))
        self.response_text.delete("1.0", tk.END)
        self.response_text.insert(tk.END, buf.get("resp", ""))
        self.thinking_count_lbl.config(text=f"{len(buf.get('think', '')):,} chars")
        self.response_count_lbl.config(text=f"{len(buf.get('resp', '')):,} chars")
        if buf.get("prompt"):
            self.prompt_text.delete("1.0", tk.END)
            self.prompt_text.insert(tk.END, buf["prompt"])
        if buf.get("q_info"):
            self.telemetry_progress_lbl.config(text=f"W{w_id} | {buf['q_info']}")

    def _dispatch_ui_event(self, msg_type: str, data: Any) -> None:
        if msg_type == "token":
            if isinstance(data, (list, tuple)) and len(data) >= 3:
                text, is_thinking, w_id = data[0], data[1], data[2]
            else:
                text, is_thinking = data[0], data[1]
                w_id = 1

            buf = self.worker_buffers.setdefault(w_id, {"think": "", "resp": "", "q_info": "", "prompt": ""})
            if is_thinking:
                buf["think"] += text
            else:
                buf["resp"] += text

            if w_id == self.current_view_worker:
                if is_thinking:
                    self.thinking_text.insert(tk.END, text)
                    self.thinking_text.see(tk.END)
                    count = len(self.thinking_text.get("1.0", tk.END)) - 1
                    self.thinking_count_lbl.config(text=f"{count:,} chars")
                else:
                    self.response_text.insert(tk.END, text)
                    self.response_text.see(tk.END)
                    count = len(self.response_text.get("1.0", tk.END)) - 1
                    self.response_count_lbl.config(text=f"{count:,} chars")

        elif msg_type == "status_chip":
            text, color = data
            self.status_chip.config(text=f"● {text}", fg=color)

        elif msg_type == "telemetry":
            tps, think_tok, out_tok, elapsed_sec = data
            self.telemetry_tps_lbl.config(text=f"tok/s: {tps:.1f}")
            self.telemetry_tokens_lbl.config(text=f"Think: {think_tok:,} | Out: {out_tok:,}")
            self.telemetry_time_lbl.config(text=f"Time: {elapsed_sec:.1f}s")

        elif msg_type == "question_start":
            if isinstance(data, (list, tuple)) and len(data) >= 5:
                qi, total, bench, prompt, w_id = data[0], data[1], data[2], data[3], data[4]
            else:
                qi, total, bench, prompt = data[0], data[1], data[2], data[3]
                w_id = 1

            buf = self.worker_buffers.setdefault(w_id, {"think": "", "resp": "", "q_info": "", "prompt": ""})
            buf["think"] = ""
            buf["resp"] = ""
            buf["prompt"] = prompt
            buf["q_info"] = f"{bench}: Q#{qi + 1} / {total}"

            if w_id in self.worker_btn_map:
                self.worker_btn_map[w_id].config(text=f"W{w_id} (Q#{qi + 1})")

            if w_id == self.current_view_worker:
                self.telemetry_progress_lbl.config(text=f"W{w_id} | {bench}: Q#{qi + 1} / {total}")
                pct = int(((qi) / max(1, total)) * 100)
                self.progress_bar["value"] = pct

                self.thinking_text.delete("1.0", tk.END)
                self.response_text.delete("1.0", tk.END)
                self.thinking_count_lbl.config(text="0 chars")
                self.response_count_lbl.config(text="0 chars")
                self.prompt_text.delete("1.0", tk.END)
                self.prompt_text.insert(tk.END, prompt)

        elif msg_type == "judge_progress":
            bench, cur, tot, score, q_id = data
            self.status_chip.config(text=f"● JUDGING {bench[:10].upper()}", fg=COLOR_VIOLET)
            self.telemetry_progress_lbl.config(text=f"Judging {bench}: {cur}/{tot} (Score: {score:.2f})")
            pct = int((cur / max(1, tot)) * 100)
            self.progress_bar["value"] = pct

            for item in self.tree_questions.get_children():
                vals = list(self.tree_questions.item(item)["values"])
                if len(vals) >= 7 and str(vals[0]) == str(q_id + 1) and str(vals[1]) == bench:
                    vals[5] = f"{score:.2f}"
                    vals[6] = "Judged"
                    self.tree_questions.item(item, values=vals)
                    break

        elif msg_type == "question_done":
            record: RecordedQuestion = data
            # Add to table
            score_str = f"{record.judgment.get('score', 0.0):.2f}" if record.judgment else "-"
            status_str = "Judged" if record.judged else ("HTTP_ERR" if record.judgment and record.judgment.get("status") == "http_error" else "Recorded")
            self.tree_questions.insert(
                "",
                tk.END,
                values=(
                    record.question_id + 1,
                    record.benchmark,
                    f"{record.thinking_tokens:,}",
                    f"{record.output_tokens:,}",
                    f"{record.tokens_per_second or 0.0:.1f}",
                    score_str,
                    status_str,
                ),
            )

        elif msg_type == "session_start":
            data_val = data
            if isinstance(data_val, tuple):
                sess, _resumed, total_existing = data_val
            else:
                sess, _resumed, total_existing = data_val, False, data_val.recorded_count

            self.active_session = sess
            self.session_badge.config(text=f"Session: {sess.session_id}")
            self.tree_questions.delete(*self.tree_questions.get_children())

            if sess.records:
                for r in sess.records:
                    score_str = f"{r.judgment.get('score', 0.0):.2f}" if r.judgment else "-"
                    status_str = "Judged" if r.judged else ("HTTP_ERR" if r.judgment and r.judgment.get("status") == "http_error" else "Recorded")
                    self.tree_questions.insert(
                        "",
                        tk.END,
                        values=(
                            r.question_id + 1,
                            r.benchmark,
                            f"{r.thinking_tokens:,}",
                            f"{r.output_tokens:,}",
                            f"{r.tokens_per_second or 0.0:.1f}",
                            score_str,
                            status_str,
                        ),
                    )
                self.status_chip.config(text=f"● RESUMED ({total_existing} done)", fg=COLOR_AMBER)
                self.telemetry_progress_lbl.config(text=f"Resumed: {total_existing} questions already completed, continuing...")
            else:
                self.status_chip.config(text="● RECORDING", fg=COLOR_GREEN)

            self.btn_start.config(state=tk.DISABLED)
            self.btn_stop.config(state=tk.NORMAL)

        elif msg_type == "benchmark_skipped":
            bench_name, done_cnt, tot_cnt = data
            self.telemetry_progress_lbl.config(text=f"Skipping {bench_name}: all {done_cnt}/{tot_cnt} questions already recorded!")
            self.status_chip.config(text=f"● SKIPPED {bench_name[:10].upper()}", fg=COLOR_GREEN)

        elif msg_type == "session_done":
            self.btn_start.config(state=tk.NORMAL)
            self.btn_stop.config(state=tk.DISABLED)
            self.status_chip.config(text="● DONE", fg=COLOR_GREEN)
            self.telemetry_progress_lbl.config(text="Session Complete")
            self.progress_bar["value"] = 100
            self._refresh_sessions_list()

        elif msg_type == "judge_done":
            self.btn_judge.config(state=tk.NORMAL)
            self._refresh_sessions_list()

        elif msg_type == "error":
            messagebox.showerror("Recorder Error", str(data))

        elif msg_type == "info":
            messagebox.showinfo("Information", str(data))

    def _on_start_recording(self, target_session: RecordingSession | None = None) -> None:
        """Start or continue running questions through FastRecorderEngine in background."""
        model_idx = self.model_cb.current()
        if model_idx < 0 or model_idx >= len(self.available_models):
            messagebox.showwarning("Model Required", "Please select a model from the dropdown.")
            return

        model = self.available_models[model_idx]
        bench_sel = self.bench_var.get()
        if bench_sel == "All Enabled":
            benchmarks = [b for b, cfg in self.config.benchmarks.items() if cfg.enabled]
        else:
            benchmarks = [bench_sel]

        limit_val = self.limit_var.get()
        sample_limit = None if limit_val == "All" else int(limit_val)
        resume_enabled = self.resume_var.get()
        chosen_session = target_session or (self.selected_session if resume_enabled else None)

        # Guard: never append another model's answers into a selected session.
        # An implicit selected session from a different model is ignored (fresh
        # session starts instead); explicit Resume passes target_session directly.
        if chosen_session is not None and target_session is None:
            sess_mid = (chosen_session.model or {}).get("id", "")
            sess_mname = (chosen_session.model or {}).get("name", "")
            if sess_mid != model.id and sess_mname != model.name:
                chosen_session = None

        try:
            num_workers = int(self.workers_var.get())
        except (ValueError, TypeError):
            num_workers = 2

        gui_self = self

        class GUICallbacks(FastRecorderCallbacks):
            def on_session_start(self, session: RecordingSession, resumed: bool = False, total_existing: int = 0) -> None:
                gui_self._ui_queue.put(("session_start", (session, resumed, total_existing)))

            def on_benchmark_start(self, bench_name: str, total_questions: int, already_recorded: int = 0) -> None:
                pass

            def on_benchmark_skipped(self, bench_name: str, recorded_count: int, total_questions: int) -> None:
                gui_self._ui_queue.put(("benchmark_skipped", (bench_name, recorded_count, total_questions)))

            def on_question_start(self, q_idx: int, total_questions: int, bench_name: str, prompt: str, worker_id: int = 1) -> None:
                gui_self._current_q_start_time = time.perf_counter()
                gui_self._ui_queue.put(("status_chip", (f"W{worker_id}: RUNNING", COLOR_AMBER)))
                gui_self._ui_queue.put(("question_start", (q_idx, total_questions, bench_name, prompt, worker_id)))

            def on_token(self, token: str, is_thinking: bool, worker_id: int = 1) -> None:
                gui_self._ui_queue.put(("token", (token, is_thinking, worker_id)))

            def on_question_done(self, record: RecordedQuestion, worker_id: int = 1) -> None:
                elapsed = (time.perf_counter() - gui_self._current_q_start_time)
                tps = record.tokens_per_second or 0.0
                gui_self._ui_queue.put(("telemetry", (tps, record.thinking_tokens, record.output_tokens, elapsed)))
                gui_self._ui_queue.put(("status_chip", (f"W{worker_id}: RECORDED", COLOR_GREEN)))
                gui_self._ui_queue.put(("question_done", record))

            def on_benchmark_done(self, bench_name: str, count: int) -> None:
                pass

            def on_session_done(self, session: RecordingSession) -> None:
                gui_self._ui_queue.put(("session_done", session))

            def on_error(self, message: str) -> None:
                gui_self._ui_queue.put(("error", message))

            def on_retry(self, q_idx: int, attempt: int, max_attempts: int, backoff: float, error: str, worker_id: int = 1) -> None:
                _max_label = max_attempts if max_attempts is not None else "∞"
                gui_self._ui_queue.put(("status_chip", (f"W{worker_id}: RETRY {attempt}/{_max_label}", COLOR_AMBER)))

        self.active_engine = FastRecorderEngine(
            config=self.config,
            model=model,
            benchmarks=benchmarks,
            sample_limit=sample_limit,
            callbacks=GUICallbacks(),
            existing_session=chosen_session,
            resume=resume_enabled,
            workers=num_workers,
        )

        worker = threading.Thread(target=self.active_engine.run, daemon=True)
        worker.start()

    def _on_stop_recording(self) -> None:
        """Signal the recording engine to stop."""
        if self.active_engine:
            self.status_chip.config(text="● STOPPING...", fg=COLOR_ROSE)
            self.active_engine.request_stop()

    def _on_judge_and_confirm(self) -> None:
        """Evaluate session and commit to main latest.json."""
        target_session = self.selected_session or self.active_session
        if not target_session or not target_session.records:
            messagebox.showinfo("No Records to Judge", "Please select or run a recording session with records first.")
            return

        confirm = messagebox.askyesno(
            "Confirm Scoring & Commit",
            f"Judge {len(target_session.records)} questions from session '{target_session.session_id}' "
            f"and commit into the main leaderboard (latest.json)?",
        )
        if not confirm:
            return

        self.status_chip.config(text="● JUDGING...", fg=COLOR_VIOLET)
        self.btn_judge.config(state=tk.DISABLED)

        def _judge_worker() -> None:
            try:
                gui_self = self

                def _progress(bench: str, cur: int, tot: int, score: float, q_id: int = 0) -> None:
                    gui_self._ui_queue.put((
                        "judge_progress",
                        (bench, cur, tot, score, q_id),
                    ))

                res = self.feeder.judge_and_confirm(target_session, on_progress=_progress)

                # Format results summary
                bench_scores = "\n".join(
                    f"  • {b}: {v['score']:.4f} ({v['correct']}/{v['total']})"
                    for b, v in res.get("benchmarks", {}).items()
                )
                msg = (
                    f"✅ Session successfully judged and committed into main leaderboard!\n\n"
                    f"Model: {res.get('model_name')}\n"
                    f"Overall Score: {res.get('overall_score')}\n\n"
                    f"Benchmarks ({len(res.get('benchmarks', {}))} evaluated):\n{bench_scores}\n\n"
                    f"Saved to: {res.get('saved_path')}"
                )
                self._ui_queue.put(("info", msg))
                self._ui_queue.put(("status_chip", ("CONFIRMED", COLOR_GREEN)))
            except Exception as e:
                self._ui_queue.put(("error", f"Judging failed: {e}"))
                self._ui_queue.put(("status_chip", ("EVAL_ERROR", COLOR_ROSE)))
            finally:
                # Tkinter is single-threaded: re-enable button + refresh list via queue.
                self._ui_queue.put(("judge_done", None))

        threading.Thread(target=_judge_worker, daemon=True).start()

    def _refresh_sessions_list(self) -> None:
        """Scan results/recordings and populate the Sessions tab."""
        self.tree_sessions.delete(*self.tree_sessions.get_children())
        sessions = list_sessions(self.config.settings.results_dir + "/recordings")
        for s in sessions:
            benches = ",".join(s.get("benchmarks", []))[:18]
            self.tree_sessions.insert(
                "",
                tk.END,
                values=(
                    s["session_id"],
                    s.get("model_name", "")[:22],
                    benches,
                    s.get("total_records", 0),
                    s.get("status", ""),
                ),
            )

    def _on_select_saved_session(self, event: Any) -> None:
        selected = self.tree_sessions.selection()
        if not selected:
            return
        item = self.tree_sessions.item(selected[0])
        sess_id = item["values"][0]
        try:
            self.selected_session = load_session(sess_id, recordings_dir=self.config.settings.results_dir + "/recordings")
            self.session_badge.config(text=f"Loaded: {self.selected_session.session_id}")
        except Exception:
            pass

    def _on_resume_selected_session(self) -> None:
        """Resume recording for the session currently selected in the sessions tab."""
        selected = self.tree_sessions.selection()
        if not selected:
            messagebox.showinfo("Select Session", "Please select a session from the list to continue.")
            return
        sess_id = self.tree_sessions.item(selected[0])["values"][0]
        try:
            loaded = load_session(sess_id, recordings_dir=self.config.settings.results_dir + "/recordings")
            self.selected_session = loaded
            self.active_session = loaded
            self.session_badge.config(text=f"Resuming: {loaded.session_id}")

            # Match model in dropdown
            sess_m_id = loaded.model.get("id")
            for idx, m in enumerate(self.available_models):
                if m.id == sess_m_id or m.name == loaded.model.get("name"):
                    self.model_cb.current(idx)
                    break

            # Load into question list and switch tabs
            self._on_load_selected_session()

            # Start recording
            self._on_start_recording(target_session=loaded)
        except Exception as e:
            messagebox.showerror("Resume Error", f"Failed to resume session: {e}")

    def _on_load_selected_session(self) -> None:
        if not self.selected_session:
            return

        self.active_session = self.selected_session
        self.tree_questions.delete(*self.tree_questions.get_children())
        for r in self.selected_session.records:
            score_str = f"{r.judgment.get('score', 0.0):.2f}" if r.judgment else "-"
            status_str = "Judged" if r.judged else ("HTTP_ERR" if r.judgment and r.judgment.get("status") == "http_error" else "Recorded")
            self.tree_questions.insert(
                "",
                tk.END,
                values=(
                    r.question_id + 1,
                    r.benchmark,
                    f"{r.thinking_tokens:,}",
                    f"{r.output_tokens:,}",
                    f"{r.tokens_per_second or 0.0:.1f}",
                    score_str,
                    status_str,
                ),
            )
        self.notebook.select(self.tab_questions)
        messagebox.showinfo("Loaded", f"Loaded session with {len(self.selected_session.records)} questions.")

    def _on_delete_selected_session(self) -> None:
        selected = self.tree_sessions.selection()
        if not selected:
            return
        sess_id = self.tree_sessions.item(selected[0])["values"][0]
        if messagebox.askyesno("Confirm Delete", f"Delete session file {sess_id}.json?"):
            delete_session(sess_id, recordings_dir=self.config.settings.results_dir + "/recordings")
            self._refresh_sessions_list()

    def _on_select_question_record(self, event: Any) -> None:
        """When user clicks a question in the tree, load its streams into view."""
        selected = self.tree_questions.selection()
        if not selected:
            return
        vals = self.tree_questions.item(selected[0])["values"]
        qi = int(vals[0]) - 1
        bench = str(vals[1]) if len(vals) > 1 else ""

        curr = self.selected_session or self.active_session
        if not curr:
            return

        # Records may complete out of order with 2+ workers, so look up by
        # (benchmark, question_id) instead of assuming list index == qid.
        rec: RecordedQuestion | None = None
        for r in curr.records:
            if r.question_id == qi and (not bench or r.benchmark == bench):
                rec = r
                break
        if rec is None:
            # Fallback: positional index for legacy sessions.
            if 0 <= qi < len(curr.records):
                rec = curr.records[qi]
            else:
                return
        self.prompt_text.delete("1.0", tk.END)
        self.prompt_text.insert(tk.END, rec.prompt)

        # Expected answer
        target = str(rec.q.get("answer") or rec.q.get("target") or rec.q.get("gold_letter") or "N/A")
        self.target_text.delete("1.0", tk.END)
        self.target_text.insert(tk.END, target)

        # Thinking text
        self.thinking_text.delete("1.0", tk.END)
        self.thinking_text.insert(tk.END, rec.thinking_text)
        self.thinking_count_lbl.config(text=f"{len(rec.thinking_text):,} chars ({rec.thinking_tokens:,} tokens)")

        # Response text
        self.response_text.delete("1.0", tk.END)
        self.response_text.insert(tk.END, rec.response)
        self.response_count_lbl.config(text=f"{len(rec.response):,} chars ({rec.output_tokens:,} tokens)")

    def _on_custom_model_dialog(self) -> None:
        """Popup dialog to add an ad-hoc custom model."""
        dlg = tk.Toplevel(self.root)
        dlg.title("Configure Custom AI Endpoint")
        dlg.geometry("460x320")
        dlg.configure(bg=COLOR_PANEL)
        dlg.transient(self.root)
        dlg.grab_set()

        pad = {"padx": 10, "pady": 4}

        tk.Label(dlg, text="Custom Model Configuration", bg=COLOR_PANEL, fg=COLOR_ACCENT, font=(FONT_FAMILY_UI, 10, "bold")).pack(pady=8)

        form = tk.Frame(dlg, bg=COLOR_PANEL)
        form.pack(fill=tk.BOTH, expand=True, padx=12)

        tk.Label(form, text="Model Name / Label:", bg=COLOR_PANEL, fg=COLOR_TEXT).grid(row=0, column=0, sticky="w", **pad)
        e_name = tk.Entry(form, width=32)
        e_name.insert(0, "My Custom AI")
        e_name.grid(row=0, column=1, sticky="w", **pad)

        tk.Label(form, text="Model ID (e.g. lm_studio/...):", bg=COLOR_PANEL, fg=COLOR_TEXT).grid(row=1, column=0, sticky="w", **pad)
        e_id = tk.Entry(form, width=32)
        e_id.insert(0, "lm_studio/custom-model")
        e_id.grid(row=1, column=1, sticky="w", **pad)

        tk.Label(form, text="API Base URL (optional):", bg=COLOR_PANEL, fg=COLOR_TEXT).grid(row=2, column=0, sticky="w", **pad)
        e_base = tk.Entry(form, width=32)
        e_base.insert(0, "http://localhost:1234/v1")
        e_base.grid(row=2, column=1, sticky="w", **pad)

        tk.Label(form, text="Thinking Effort:", bg=COLOR_PANEL, fg=COLOR_TEXT).grid(row=3, column=0, sticky="w", **pad)
        e_effort = ttk.Combobox(form, values=["max", "high", "medium", "low"], width=12, state="readonly")
        e_effort.set("max")
        e_effort.grid(row=3, column=1, sticky="w", **pad)

        def _save_custom() -> None:
            name = e_name.get().strip() or "Custom AI"
            mid = e_id.get().strip() or "custom-ai"
            base = e_base.get().strip() or None
            effort = e_effort.get().strip() or "max"

            new_model = ModelConfig(
                id=mid,
                name=name,
                api_base=base,
                thinking_effort=effort,
                max_tokens=16384,
            )
            self.available_models.append(new_model)
            self.model_names.append(f"{name} ({mid})")
            self.model_cb["values"] = self.model_names
            self.model_var.set(self.model_names[-1])
            dlg.destroy()

        btn_box = tk.Frame(dlg, bg=COLOR_PANEL)
        btn_box.pack(fill=tk.X, pady=10)
        ttk.Button(btn_box, text="Add Model", style="Primary.TButton", command=_save_custom).pack(side=tk.RIGHT, padx=12)
        ttk.Button(btn_box, text="Cancel", style="Action.TButton", command=dlg.destroy).pack(side=tk.RIGHT, padx=4)

    def _on_close(self) -> None:
        if self.active_engine and self.active_engine.is_running:
            if messagebox.askyesno("Exit Confirmation", "Recording is currently in progress. Stop and exit?"):
                self.active_engine.request_stop()
                self.root.destroy()
        else:
            self.root.destroy()


def main(config_path: str = "config.yaml") -> None:
    """Entry point for the GUI application."""
    root = tk.Tk()
    FastRecorderGUI(root, config_path=config_path)
    root.mainloop()


if __name__ == "__main__":
    main()
