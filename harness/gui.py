#!/usr/bin/env python3
"""GD Harness GUI — cross-platform, low-overhead Tkinter front-end.

    python3 harness/gui.py

Everything the CLI does, with a live preview of the frame sent to the model,
a decision log, and any model provider (OpenAI-compatible, Anthropic, Gemini,
local llama.cpp/Ollama/...). Settings persist to harness/config.json.
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from PIL import Image, ImageTk

import providers
import settings
from brain import Brain
from engine import HarnessEngine, make_run_config

PREVIEW_W = 480
PREVIEW_H = 216

PROVIDER_KEYS = list(providers.PROVIDERS.keys())
LABEL_TO_PROVIDER = {v["label"]: k for k, v in providers.PROVIDERS.items()}
PROVIDER_TO_LABEL = {k: v["label"] for k, v in providers.PROVIDERS.items()}
BASE_HINTS = {
    "openai": "llama.cpp: http://127.0.0.1:9932/v1  ·  OpenRouter: https://openrouter.ai/api/v1"
              "  ·  OpenAI: https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com",
}


class App:
    def __init__(self, root: tk.Tk, config_path: str | None = None):
        self.root = root
        self.config_path = config_path or settings.DEFAULT_CONFIG_PATH
        self.cfg = settings.load_config(self.config_path)
        self.q: queue.Queue = queue.Queue()
        self.engine: HarnessEngine | None = None
        self.worker: threading.Thread | None = None
        self._photo = None
        self._run_in = 0
        self._run_out = 0
        self._inputs: list = []

        root.title("GD Harness — Geometry Dash LLM pilot")
        root.geometry("1060x760")
        root.minsize(1000, 700)

        # fonts derived from the platform defaults so it looks native
        base = tkfont.nametofont("TkDefaultFont").actual()
        self.fam = base["family"]
        size = base["size"]
        self.fsize = size if size > 0 else 10
        self.mono = tkfont.nametofont("TkFixedFont").actual()["family"]

        # --- state variables ------------------------------------------------
        self.provider_var = tk.StringVar()
        self.base_url_var = tk.StringVar()
        self.model_var = tk.StringVar()
        self.api_key_var = tk.StringVar()
        self.show_key_var = tk.BooleanVar(value=False)
        self.remember_key_var = tk.BooleanVar(value=False)
        self.timeout_var = tk.StringVar()
        self.max_tokens_var = tk.StringVar()
        self.temp_var = tk.StringVar()
        self.think_var = tk.BooleanVar()
        self.serial_var = tk.StringVar()
        self.device_status_var = tk.StringVar()
        self.tap_x_var = tk.StringVar()
        self.tap_y_var = tk.StringVar()
        self.width_var = tk.StringVar()
        self.tick_var = tk.StringVar()
        self.max_ticks_var = tk.StringVar()
        self.dry_var = tk.BooleanVar()
        self.save_frames_var = tk.BooleanVar()
        self.ocr_var = tk.BooleanVar()
        self.stop_complete_var = tk.BooleanVar()
        self.conn_var = tk.StringVar()
        self.base_hint_var = tk.StringVar()
        self.key_hint_var = tk.StringVar()
        self.status_var = tk.StringVar(value="Idle.")
        self.log_path_var = tk.StringVar()
        self.tick_count_var = tk.StringVar(value="0")
        self.attempts_var = tk.StringVar(value="0")
        self.pct_var = tk.StringVar(value="—")
        self.latency_var = tk.StringVar(value="—")
        self.tokens_var = tk.StringVar(value="0 / 0")
        self.action_var = tk.StringVar(value="—")
        self.state_var = tk.StringVar(value="state: —")
        self.why_var = tk.StringVar(value="")

        self._provider_memory: dict = {}
        self._keys: dict = {}
        self._model_lists: dict = {}

        self._build_style()
        self._build_ui()
        self._load_into_vars()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Control-Return>", lambda e: self._on_start())
        self.root.bind("<Escape>", lambda e: self._on_stop())
        self.root.after(50, self._poll)
        self._on_refresh_devices(silent=True)

    # ------------------------------------------------------------------ style
    def _build_style(self) -> None:
        st = ttk.Style()
        if "clam" in st.theme_names():
            st.theme_use("clam")
        f, fs, mono = self.fam, self.fsize, self.mono
        st.configure(".", font=(f, fs))
        st.configure("Card.TLabelframe", padding=(10, 8))
        st.configure("Card.TLabelframe.Label", font=(f, fs, "bold"))
        st.configure("Muted.TLabel", foreground="#5b6270", font=(f, max(7, fs - 1)))
        st.configure("Good.TLabel", foreground="#15803d")
        st.configure("Bad.TLabel", foreground="#b91c1c")
        st.configure("Warn.TLabel", foreground="#b45309")
        st.configure("Action.TLabel", font=(f, fs + 5, "bold"))
        st.configure("StatsValue.TLabel", font=(f, fs + 2, "bold"))
        st.configure("StatsCaption.TLabel", foreground="#5b6270", font=(f, max(7, fs - 1)))
        st.configure("Accent.TButton", foreground="white", background="#2563eb",
                     padding=(16, 8), font=(f, fs, "bold"), borderwidth=0)
        st.map("Accent.TButton",
               background=[("disabled", "#9db7ef"), ("pressed", "#1e40af"), ("active", "#1d4ed8")],
               foreground=[("disabled", "white")])
        st.configure("Stop.TButton", padding=(16, 8), font=(f, fs, "bold"))
        root_bg = st.lookup("TFrame", "background") or "#d9d9d9"
        try:
            self.root.configure(bg=root_bg)
        except tk.TclError:
            pass

    # --------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        f, fs, mono = self.fam, self.fsize, self.mono

        # status bar (packed first so it stays at the bottom)
        bar = ttk.Frame(self.root, padding=(12, 5))
        bar.pack(side="bottom", fill="x")
        ttk.Separator(self.root).pack(side="bottom", fill="x")
        self.status_lbl = ttk.Label(bar, textvariable=self.status_var, anchor="w")
        self.status_lbl.pack(side="left", fill="x", expand=True)
        ttk.Label(bar, textvariable=self.log_path_var, style="Muted.TLabel",
                  anchor="e").pack(side="right")

        main = ttk.Frame(self.root, padding=(12, 10))
        main.pack(fill="both", expand=True)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left.columnconfigure(0, weight=1)

        # ============================ Model card ============================
        mf = ttk.LabelFrame(left, text=" Model ", style="Card.TLabelframe")
        mf.grid(row=0, column=0, sticky="ew")
        mf.columnconfigure(1, weight=1)

        r = 0
        ttk.Label(mf, text="Provider").grid(row=r, column=0, sticky="w", pady=3)
        self.provider_box = ttk.Combobox(mf, textvariable=self.provider_var,
                                         values=[PROVIDER_TO_LABEL[k] for k in PROVIDER_KEYS],
                                         state="readonly")
        self.provider_box.grid(row=r, column=1, columnspan=2, sticky="ew", pady=3)
        self.provider_box.bind("<<ComboboxSelected>>", self._on_provider_change)
        self._inputs.append(self.provider_box)

        r += 1
        ttk.Label(mf, text="Base URL").grid(row=r, column=0, sticky="w", pady=3)
        self.base_entry = ttk.Entry(mf, textvariable=self.base_url_var)
        self.base_entry.grid(row=r, column=1, columnspan=2, sticky="ew", pady=3)
        self.base_entry.bind("<FocusOut>", lambda e: self._update_hints())
        self._inputs.append(self.base_entry)

        r += 1
        self.base_hint = ttk.Label(mf, textvariable=self.base_hint_var, style="Muted.TLabel",
                                   wraplength=390, justify="left")
        self.base_hint.grid(row=r, column=1, columnspan=2, sticky="w")

        r += 1
        ttk.Label(mf, text="Model").grid(row=r, column=0, sticky="w", pady=3)
        self.model_box = ttk.Combobox(mf, textvariable=self.model_var)
        self.model_box.grid(row=r, column=1, sticky="ew", pady=3)
        self._inputs.append(self.model_box)
        self.fetch_btn = ttk.Button(mf, text="Fetch", width=6, command=self._on_fetch_models)
        self.fetch_btn.grid(row=r, column=2, sticky="e", padx=(6, 0), pady=3)

        r += 1
        ttk.Label(mf, text="API key").grid(row=r, column=0, sticky="w", pady=3)
        self.api_key_entry = ttk.Entry(mf, textvariable=self.api_key_var, show="*")
        self.api_key_entry.grid(row=r, column=1, sticky="ew", pady=3)
        self._inputs.append(self.api_key_entry)
        ttk.Checkbutton(mf, text="Show", variable=self.show_key_var,
                        command=self._toggle_show_key).grid(row=r, column=2, sticky="w",
                                                            padx=(6, 0), pady=3)

        r += 1
        self.key_hint = ttk.Label(mf, textvariable=self.key_hint_var, style="Muted.TLabel",
                                  wraplength=390, justify="left")
        self.key_hint.grid(row=r, column=1, columnspan=2, sticky="w")

        r += 1
        ttk.Checkbutton(mf, text="Remember key in config.json (plain text)",
                        variable=self.remember_key_var).grid(
            row=r, column=1, columnspan=2, sticky="w", pady=(2, 4))

        r += 1
        nums = ttk.Frame(mf)
        nums.grid(row=r, column=0, columnspan=3, sticky="ew", pady=(6, 4))
        ttk.Label(nums, text="Timeout (s)", style="Muted.TLabel").grid(row=0, column=0, padx=(0, 3))
        self._inputs.append(ttk.Spinbox(nums, from_=1, to=600, increment=1,
                                        textvariable=self.timeout_var, width=5))
        self._inputs[-1].grid(row=0, column=1, padx=(0, 10))
        ttk.Label(nums, text="Max tokens", style="Muted.TLabel").grid(row=0, column=2, padx=(0, 3))
        self._inputs.append(ttk.Spinbox(nums, from_=4, to=8192, increment=4,
                                        textvariable=self.max_tokens_var, width=5))
        self._inputs[-1].grid(row=0, column=3, padx=(0, 10))
        ttk.Label(nums, text="Temp", style="Muted.TLabel").grid(row=0, column=4, padx=(0, 3))
        self._inputs.append(ttk.Spinbox(nums, from_=0, to=2, increment=0.05,
                                        textvariable=self.temp_var, width=5))
        self._inputs[-1].grid(row=0, column=5)

        r += 1
        self.think_check = ttk.Checkbutton(
            mf, text="Disable thinking (Qwen chat_template_kwargs / Gemini thinkingBudget)",
            variable=self.think_var)
        self.think_check.grid(row=r, column=0, columnspan=3, sticky="w", pady=(2, 4))
        self._inputs.append(self.think_check)

        r += 1
        trow = ttk.Frame(mf)
        trow.grid(row=r, column=0, columnspan=3, sticky="ew", pady=(2, 0))
        self.test_btn = ttk.Button(trow, text="Test connection", command=self._on_test)
        self.test_btn.pack(side="left")
        self.conn_lbl = ttk.Label(trow, textvariable=self.conn_var, style="Muted.TLabel",
                                  wraplength=300, justify="left")
        self.conn_lbl.pack(side="left", padx=(8, 0), fill="x", expand=True)

        # ============================ Game card =============================
        gf = ttk.LabelFrame(left, text=" Game & loop ", style="Card.TLabelframe")
        gf.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        gf.columnconfigure(1, weight=1)

        r = 0
        ttk.Label(gf, text="Device").grid(row=r, column=0, sticky="w", pady=3)
        self.device_box = ttk.Combobox(gf, textvariable=self.serial_var, values=[""])
        self.device_box.grid(row=r, column=1, sticky="ew", pady=3)
        self._inputs.append(self.device_box)
        self.refresh_btn = ttk.Button(gf, text="Refresh", width=8,
                                      command=self._on_refresh_devices)
        self.refresh_btn.grid(row=r, column=2, sticky="e", padx=(6, 0), pady=3)

        r += 1
        ttk.Label(gf, textvariable=self.device_status_var, style="Muted.TLabel",
                  wraplength=430, justify="left").grid(row=r, column=1, columnspan=2, sticky="w")

        r += 1
        nums = ttk.Frame(gf)
        nums.grid(row=r, column=0, columnspan=3, sticky="ew", pady=(6, 2))
        row1 = [("Tap X", self.tap_x_var, 5), ("Tap Y", self.tap_y_var, 5),
                ("Frame W", self.width_var, 4)]
        for i, (label, var, w) in enumerate(row1):
            ttk.Label(nums, text=label, style="Muted.TLabel").grid(row=0, column=2 * i, padx=(0 if i == 0 else 10, 3))
            sp = ttk.Spinbox(nums, from_=0, to=9999, increment=10, textvariable=var, width=w)
            sp.grid(row=0, column=2 * i + 1)
            self._inputs.append(sp)

        r += 1
        nums2 = ttk.Frame(gf)
        nums2.grid(row=r, column=0, columnspan=3, sticky="ew", pady=(2, 4))
        row2 = [("Tick delay (s)", self.tick_var, 5), ("Max ticks (0=∞)", self.max_ticks_var, 6)]
        for i, (label, var, w) in enumerate(row2):
            ttk.Label(nums2, text=label, style="Muted.TLabel").grid(row=0, column=2 * i, padx=(0 if i == 0 else 12, 3))
            sp = ttk.Spinbox(nums2, from_=0, to=100000, increment=1, textvariable=var, width=w)
            sp.grid(row=0, column=2 * i + 1)
            self._inputs.append(sp)

        r += 1
        opts = ttk.Frame(gf)
        opts.grid(row=r, column=0, columnspan=3, sticky="ew", pady=(2, 0))
        opts.columnconfigure(1, weight=1)
        checks = [
            ("Dry run (no touch)", self.dry_var, 0, 0),
            ("Save frames", self.save_frames_var, 0, 1),
            ("OCR progress", self.ocr_var, 1, 0),
            ("Stop on complete", self.stop_complete_var, 1, 1),
        ]
        for text, var, rr, cc in checks:
            cb = ttk.Checkbutton(opts, text=text, variable=var)
            cb.grid(row=rr, column=cc, sticky="w", pady=1)
            self._inputs.append(cb)

        # ============================ Buttons ===============================
        btns = ttk.Frame(left)
        btns.grid(row=2, column=0, sticky="ew", pady=(12, 0))
        self.start_btn = ttk.Button(btns, text="Start  (Ctrl+Enter)", style="Accent.TButton",
                                    command=self._on_start)
        self.start_btn.pack(side="left", fill="x", expand=True)
        self.stop_btn = ttk.Button(btns, text="Stop  (Esc)", style="Stop.TButton",
                                   command=self._on_stop, state="disabled")
        self.stop_btn.pack(side="left", padx=(8, 0))

        # ============================ Right column ==========================
        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=1)

        pf = ttk.LabelFrame(right, text=" Live view (frame sent to the model) ",
                            style="Card.TLabelframe")
        pf.grid(row=0, column=0, sticky="ew")
        self.canvas = tk.Canvas(pf, width=PREVIEW_W, height=PREVIEW_H, bg="#0e0f13",
                                highlightthickness=0)
        self.canvas.pack()
        self.canvas_img = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas_ph = self.canvas.create_text(
            PREVIEW_W // 2, PREVIEW_H // 2, fill="#6b7280", justify="center",
            font=(f, fs + 1),
            text="Start a level in Geometry Dash (practice mode is fine),\nthen press Start.")

        arow = ttk.Frame(pf)
        arow.pack(fill="x", pady=(8, 0))
        self.action_lbl = ttk.Label(arow, textvariable=self.action_var, style="Action.TLabel")
        self.action_lbl.pack(side="left")
        self.state_lbl = ttk.Label(arow, textvariable=self.state_var)
        self.state_lbl.pack(side="left", padx=(12, 0))
        ttk.Label(arow, textvariable=self.why_var, style="Muted.TLabel").pack(
            side="right")

        # stats strip
        sf = ttk.Frame(right)
        sf.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        stats = [("TICKS", self.tick_count_var), ("ATTEMPTS", self.attempts_var),
                 ("PROGRESS", self.pct_var), ("LATENCY", self.latency_var),
                 ("TOKENS IN / OUT", self.tokens_var)]
        for i, (cap, var) in enumerate(stats):
            cell = ttk.Frame(sf)
            cell.grid(row=0, column=i, sticky="w", padx=(0 if i == 0 else 18, 0))
            ttk.Label(cell, textvariable=var, style="StatsValue.TLabel").pack(anchor="w")
            ttk.Label(cell, text=cap, style="StatsCaption.TLabel").pack(anchor="w")

        lf = ttk.LabelFrame(right, text=" Decisions ", style="Card.TLabelframe")
        lf.grid(row=2, column=0, sticky="nsew", pady=(10, 0))
        lf.columnconfigure(0, weight=1)
        lf.rowconfigure(0, weight=1)
        self.log_text = tk.Text(lf, height=10, wrap="none", state="disabled",
                                bg="#14161c", fg="#d7dae0", insertbackground="#d7dae0",
                                relief="flat", padx=8, pady=6, font=(mono, max(8, fs - 1)),
                                highlightthickness=0, spacing1=1, spacing3=1)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(lf, orient="vertical", command=self.log_text.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=sb.set)
        self.log_text.tag_configure("hold", foreground="#4ade80")
        self.log_text.tag_configure("release", foreground="#94a3b8")
        self.log_text.tag_configure("planned", foreground="#fbbf24")
        self.log_text.tag_configure("err", foreground="#f87171")
        self.log_text.tag_configure("sys", foreground="#60a5fa")

    # ------------------------------------------------------------- form <-> vars
    def _load_into_vars(self) -> None:
        c = self.cfg
        provider = c.get("provider") if c.get("provider") in providers.PROVIDERS else "openai"
        self._current_provider = provider
        self.provider_var.set(PROVIDER_TO_LABEL[provider])
        self.base_url_var.set(c.get("base_url") or providers.PROVIDERS[provider]["base_url"])
        self.model_var.set(c.get("model") or "")
        self.api_key_var.set(c.get("api_key") or "")
        self.remember_key_var.set(bool(c.get("remember_key")))
        self.timeout_var.set(str(c.get("timeout", 60)))
        self.max_tokens_var.set(str(c.get("max_tokens", 48)))
        self.temp_var.set(str(c.get("temperature", 0.15)))
        self.think_var.set(bool(c.get("disable_thinking", True)))
        self.serial_var.set(c.get("serial") or "")
        self.tap_x_var.set(str(c.get("tap_x", 1200)))
        self.tap_y_var.set(str(c.get("tap_y", 540)))
        self.width_var.set(str(c.get("frame_width", 640)))
        self.tick_var.set(str(c.get("tick_delay", 0.0)))
        self.max_ticks_var.set(str(c.get("max_ticks", 0)))
        self.dry_var.set(bool(c.get("dry_run")))
        self.save_frames_var.set(bool(c.get("save_frames")))
        self.ocr_var.set(bool(c.get("ocr")))
        self.stop_complete_var.set(bool(c.get("stop_on_complete", True)))
        self._provider_memory = {provider: {"base_url": self.base_url_var.get(),
                                            "model": self.model_var.get()}}
        self._keys = {provider: self.api_key_var.get()}
        self._model_lists = {provider: []}
        self._update_hints()

    def _selected_provider(self) -> str:
        return LABEL_TO_PROVIDER.get(self.provider_var.get(), "openai")

    def _update_hints(self) -> None:
        key = self._selected_provider()
        self.base_hint_var.set(BASE_HINTS.get(key, ""))
        base = self.base_url_var.get().strip() or providers.PROVIDERS[key]["base_url"]
        if providers.is_local_url(base):
            txt = "Local endpoint: API key is optional."
        else:
            envs = providers.env_key_names(key, base)[1:3]
            txt = ("Leave blank to use env var  " + "  or  ".join(envs)) if envs else ""
        self.key_hint_var.set(txt)

    def _on_provider_change(self, *_):
        new = self._selected_provider()
        old = self._current_provider
        if new == old:
            return
        self._provider_memory[old] = {"base_url": self.base_url_var.get().strip(),
                                      "model": self.model_var.get().strip()}
        self._keys[old] = self.api_key_var.get().strip()
        mem = self._provider_memory.get(new) or {
            "base_url": providers.PROVIDERS[new]["base_url"], "model": ""}
        self.base_url_var.set(mem["base_url"] or providers.PROVIDERS[new]["base_url"])
        self.model_var.set(mem["model"])
        self.api_key_var.set(self._keys.get(new, ""))
        self.model_box.configure(values=self._model_lists.get(new, []))
        self._current_provider = new
        self._update_hints()

    def _toggle_show_key(self) -> None:
        self.api_key_entry.configure(show="" if self.show_key_var.get() else "*")

    @staticmethod
    def _to_float(var, default: float) -> float:
        try:
            return float(str(var.get()).replace(",", "."))
        except (ValueError, tk.TclError):
            return default

    @staticmethod
    def _to_int(var, default: int) -> int:
        try:
            return int(float(str(var.get())))
        except (ValueError, tk.TclError):
            return default

    def _collect_config(self) -> dict:
        cfg = dict(self.cfg)
        cfg.update({
            "provider": self._selected_provider(),
            "base_url": self.base_url_var.get().strip(),
            "model": self.model_var.get().strip(),
            "api_key": self.api_key_var.get().strip(),
            "remember_key": bool(self.remember_key_var.get()),
            "timeout": max(1.0, self._to_float(self.timeout_var, 60.0)),
            "max_tokens": max(4, self._to_int(self.max_tokens_var, 48)),
            "temperature": self._to_float(self.temp_var, 0.15),
            "disable_thinking": bool(self.think_var.get()),
            "serial": self.serial_var.get().strip(),
            "tap_x": self._to_int(self.tap_x_var, 1200),
            "tap_y": self._to_int(self.tap_y_var, 540),
            "frame_width": max(160, self._to_int(self.width_var, 640)),
            "tick_delay": max(0.0, self._to_float(self.tick_var, 0.0)),
            "max_ticks": max(0, self._to_int(self.max_ticks_var, 0)),
            "dry_run": bool(self.dry_var.get()),
            "ocr": bool(self.ocr_var.get()),
            "save_frames": bool(self.save_frames_var.get()),
            "stop_on_complete": bool(self.stop_complete_var.get()),
        })
        return cfg

    def _persist(self) -> None:
        settings.save_config(self._collect_config(), self.config_path)

    # --------------------------------------------------------------- helpers
    def _set_status(self, text: str, style: str = "TLabel") -> None:
        self.status_var.set(text)
        self.status_lbl.configure(style=style)

    def _set_conn(self, text: str, style: str = "Muted.TLabel") -> None:
        self.conn_var.set(text)
        self.conn_lbl.configure(style=style)

    def _append_log(self, line: str, tag: str = "") -> None:
        t = self.log_text
        t.configure(state="normal")
        t.insert("end", line + "\n", tag or ())
        n = int(t.index("end-1c").split(".")[0])
        if n > 600:
            t.delete("1.0", f"{n - 600}.0")
        t.see("end")
        t.configure(state="disabled")

    def _set_running(self, running: bool) -> None:
        if running:
            self.start_btn.state(["disabled"])
            self.stop_btn.state(["!disabled"])
            self.test_btn.state(["disabled"])
            self.fetch_btn.state(["disabled"])
            self.refresh_btn.state(["disabled"])
            for w in self._inputs:
                try:
                    w.state(["disabled"])
                except (AttributeError, tk.TclError):
                    pass
        else:
            self.start_btn.state(["!disabled"])
            self.stop_btn.state(["disabled"])
            self.test_btn.state(["!disabled"])
            self.fetch_btn.state(["!disabled"])
            self.refresh_btn.state(["!disabled"])
            for w in self._inputs:
                try:
                    w.state(["!disabled"])
                except (AttributeError, tk.TclError):
                    pass

    # -------------------------------------------------------------- workers
    def _on_refresh_devices(self, silent: bool = False) -> None:
        self.refresh_btn.state(["disabled"])
        if not silent:
            self.device_status_var.set("Scanning for devices…")

        def work():
            try:
                devs = adb.list_devices()
                self.q.put(("devices", {"ok": True, "devices": devs}))
            except Exception as e:
                self.q.put(("devices", {"ok": False, "error": str(e)}))

        import adb  # local import keeps module import order simple
        threading.Thread(target=work, daemon=True).start()

    def _handle_devices(self, data: dict) -> None:
        self.refresh_btn.state(["!disabled"])
        if not data.get("ok"):
            self.device_status_var.set(f"adb unavailable: {data.get('error', '')[:90]}")
            self.device_box.configure(values=[""])
            return
        devs = data.get("devices", [])
        ready = [s for s, st in devs if st == "device"]
        others = [f"{s} ({st})" for s, st in devs if st != "device"]
        self.device_box.configure(values=[""] + ready)
        cur = self.serial_var.get().strip()
        if not cur and len(ready) == 1:
            self.serial_var.set(ready[0])
        msg = (f"{len(ready)} device(s) ready" + (" — " + ", ".join(ready) if ready else "")) if ready \
            else "No device ready — connect the phone with USB debugging enabled."
        if others:
            msg += "  ·  " + ", ".join(others)
        self.device_status_var.set(msg)

    def _on_fetch_models(self) -> None:
        key = self._selected_provider()
        base = self.base_url_var.get().strip()
        api = self.api_key_var.get().strip()
        self.fetch_btn.state(["disabled"])
        self._set_conn("Fetching model list…", "Muted.TLabel")

        def work():
            try:
                api_key = providers.resolve_api_key(key, base, api)
                models = providers.list_models(key, base, api_key)
                self.q.put(("models", {"ok": True, "provider": key, "models": models}))
            except Exception as e:
                self.q.put(("models", {"ok": False, "provider": key, "error": str(e)}))

        threading.Thread(target=work, daemon=True).start()

    def _handle_models(self, data: dict) -> None:
        self.fetch_btn.state(["!disabled"])
        if not data.get("ok"):
            self._set_conn(f"Model list failed: {data.get('error', '')[:120]}", "Bad.TLabel")
            return
        key = data["provider"]
        models = data.get("models", [])
        self._model_lists[key] = models
        if key == self._selected_provider():
            self.model_box.configure(values=models)
        if models:
            self._set_conn(f"{len(models)} models available — pick one from the Model list.",
                           "Good.TLabel")
            if self.model_var.get().strip() not in models and len(models) == 1:
                self.model_var.set(models[0])
        else:
            self._set_conn("Endpoint returned no models; type the model name manually.",
                           "Warn.TLabel")

    def _on_test(self) -> None:
        cfg = self._collect_config()
        rcfg = make_run_config(cfg)
        self._persist()
        if not rcfg.model:
            self._set_conn("Enter a model name first.", "Bad.TLabel")
            return
        self.test_btn.state(["disabled"])
        self._set_conn("Testing connection…", "Muted.TLabel")

        def work():
            b = Brain(provider=rcfg.provider, base_url=rcfg.base_url, model=rcfg.model,
                      api_key=rcfg.api_key, timeout=min(rcfg.timeout, 45.0),
                      max_tokens=16, temperature=0.0,
                      disable_thinking=rcfg.disable_thinking, extra_body=rcfg.extra_body)
            try:
                res = b.test()
            finally:
                b.close()
            self.q.put(("test", res))

        threading.Thread(target=work, daemon=True).start()

    def _handle_test(self, res: dict) -> None:
        self.test_btn.state(["!disabled"])
        if res.get("ok"):
            self._set_conn(f"Connected in {res.get('latency_ms', 0):.0f} ms — "
                           f"model replied '{res.get('message', '')[:40]}'", "Good.TLabel")
        else:
            self._set_conn(f"Failed: {res.get('message', 'unknown error')[:200]}", "Bad.TLabel")

    def _run_engine(self) -> None:
        try:
            self.engine.run()
        except Exception as e:  # engine.run catches everything; belt and braces
            self.q.put(("finish", {"reason": "error", "error": f"{type(e).__name__}: {e}",
                                   "ticks": 0, "calls": 0, "retries": 0, "errors": 0,
                                   "in_tokens": 0, "out_tokens": 0, "elapsed_s": 0,
                                   "csv": "", "frames_dir": None}))

    # -------------------------------------------------------------- controls
    def _on_start(self) -> None:
        if self.engine is not None:
            return
        cfg = self._collect_config()
        rcfg = make_run_config(cfg)
        if not rcfg.model:
            self._set_conn("Enter a model name first.", "Bad.TLabel")
            return
        if not rcfg.api_key and not providers.is_local_url(rcfg.base_url):
            names = ", ".join(providers.env_key_names(rcfg.provider, rcfg.base_url)[:3])
            self._set_conn(f"Missing API key. Enter one, or set: {names}", "Bad.TLabel")
            return
        self._persist()
        self._run_in = 0
        self._run_out = 0
        self.tick_count_var.set("0")
        self.attempts_var.set("0")
        self.pct_var.set("—")
        self.latency_var.set("—")
        self.tokens_var.set("0 / 0")
        self.action_var.set("—")
        self.why_var.set("")
        self.action_lbl.configure(foreground="#374151")
        self.state_var.set("state: —")
        self.canvas.itemconfigure(self.canvas_img, image="")
        self.canvas.itemconfigure(self.canvas_ph, state="normal")
        self.log_path_var.set("")
        self._append_log(f"--- run start: {rcfg.provider} | {rcfg.model} | "
                         f"{rcfg.base_url}{' | DRY' if rcfg.dry_run else ''} ---", "sys")
        self.engine = HarnessEngine(rcfg, on_event=lambda k, d: self.q.put((k, d)))
        self.worker = threading.Thread(target=self._run_engine, daemon=True)
        self._set_running(True)
        self._set_status("Running — waiting for the first tick…")
        self.worker.start()

    def _on_stop(self) -> None:
        if self.engine is not None:
            self._set_status("Stopping…", "Warn.TLabel")
            self.stop_btn.state(["disabled"])
            self.engine.request_stop()

    # ----------------------------------------------------------- event pipe
    def _poll(self) -> None:
        try:
            for _ in range(40):
                kind, data = self.q.get_nowait()
                if kind == "tick":
                    self._handle_tick(data)
                elif kind == "log":
                    self._append_log(str(data), "sys")
                elif kind == "finish":
                    self._handle_finish(data)
                elif kind == "test":
                    self._handle_test(data)
                elif kind == "models":
                    self._handle_models(data)
                elif kind == "devices":
                    self._handle_devices(data)
        except queue.Empty:
            pass
        except tk.TclError:
            return
        self.root.after(50, self._poll)

    @staticmethod
    def _format_row(r: dict) -> tuple[str, str]:
        if r.get("error"):
            return f"[{r['tick']:04d}] ERROR  {r['error']}", "err"
        if r.get("planned"):
            return (f"[{r['tick']:04d}] {r['action']:>7}  state={r['state']:<8}  "
                    f"(planned)", "planned")
        line = (f"[{r['tick']:04d}] {r['action']:>7}  state={r['state']:<8} "
                f"mode={r['mode']:<7} {r['latency_ms']:>5.0f}ms  {r['why']}")
        return line, ("hold" if r["action"] == "hold" else "release")

    def _handle_tick(self, data: dict) -> None:
        r = data["row"]
        preview: Image.Image = data["preview"]
        if preview is not None:
            w = PREVIEW_W
            h = max(1, round(preview.height * w / preview.width))
            img = preview if preview.width == w else preview.resize((w, h), Image.LANCZOS)
            if img.height != PREVIEW_H:
                img = img.crop((0, 0, PREVIEW_W, min(img.height, PREVIEW_H)))
            self._photo = ImageTk.PhotoImage(img)
            self.canvas.itemconfigure(self.canvas_img, image=self._photo)
            self.canvas.itemconfigure(self.canvas_ph, state="hidden")

        action = r["action"].upper()
        if r.get("planned"):
            action += " · planned"
        self.action_var.set(action)
        self.action_lbl.configure(foreground=("#15803d" if r["action"] == "hold"
                                              else "#64748b"))
        self.state_var.set(f"state: {r['state']}"
                           + (f"   ·   why: {r['why']}" if r.get("why") and not r.get("error") else ""))
        self.why_var.set(("error: " + r["error"][:70]) if r.get("error") else "")
        self.tick_count_var.set(str(r["tick"] + 1))
        self.attempts_var.set(str(r["attempts"]))
        self.pct_var.set(f"{r['pct']}%" if r["pct"] != "" else "—")
        self.latency_var.set("planned" if r.get("planned") else f"{r['latency_ms']:.0f} ms")
        self._run_in += int(r["in_tokens"] or 0)
        self._run_out += int(r["out_tokens"] or 0)
        self.tokens_var.set(f"{self._run_in} / {self._run_out}")
        line, tag = self._format_row(r)
        self._append_log(line, tag)
        if self.engine is not None:
            self._set_status(f"Running — tick {r['tick'] + 1}: {r['action'].upper()}"
                             f" · state {r['state']}"
                             + (" · planned" if r.get("planned") else ""))

    def _handle_finish(self, s: dict) -> None:
        self.engine = None
        self.worker = None
        if self.root is None:
            return
        self._set_running(False)
        reason = s.get("reason", "finished")
        msg = {
            "complete": ("Level complete!", "Good.TLabel"),
            "stopped": ("Stopped.", "TLabel"),
            "max-ticks": ("Stopped: max ticks reached.", "TLabel"),
            "api-error": (f"Stopped: API error — {s.get('error', '')[:120]}", "Bad.TLabel"),
            "parse-error": ("Stopped: the model did not return valid JSON 3 times.", "Bad.TLabel"),
            "error": (f"Error: {s.get('error', '')[:140]}", "Bad.TLabel"),
            "finished": ("Finished.", "TLabel"),
        }.get(reason, (reason, "TLabel"))
        self._set_status(msg[0], msg[1])
        self._append_log(
            f"[run] {reason} · ticks={s.get('ticks', 0)} calls={s.get('calls', 0)} "
            f"retries={s.get('retries', 0)} api_errors={s.get('errors', 0)} "
            f"tokens={s.get('in_tokens', 0)}/{s.get('out_tokens', 0)} "
            f"· {s.get('elapsed_s', 0)}s", "sys")
        if s.get("csv"):
            self._append_log(f"[run] log: {s['csv']}", "sys")
            self.log_path_var.set(os.path.basename(s["csv"]))
        if s.get("frames_dir"):
            self._append_log(f"[run] frames: {s['frames_dir']}", "sys")

    def _on_close(self) -> None:
        if self.engine is not None:
            self.engine.request_stop()
            if self.worker is not None:
                self.worker.join(timeout=2.5)
        try:
            self._persist()
        except Exception:
            pass
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def _enable_dpi_awareness() -> None:
    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass


def main() -> None:
    ap = argparse.ArgumentParser(description="GD Harness GUI")
    ap.add_argument("--config", default=None, help="config.json path")
    args = ap.parse_args()
    _enable_dpi_awareness()
    root = tk.Tk()
    App(root, args.config)
    root.mainloop()


if __name__ == "__main__":
    main()
