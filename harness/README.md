# GD Harness — any-model pilot for Geometry Dash (Blast Processing, level 17)

A custom real-time harness that plays Geometry Dash on an Android device
(via adb/scrcpy transport) with **any vision-capable LLM** as the brain —
local or cloud (OpenAI, OpenRouter, Groq, Anthropic, Gemini, Ollama,
llama.cpp, ...). No prerecorded macros, no narrow-domain AI, and a
cross-platform, low-overhead GUI on top.

```
screencap ──> downscale JPEG ──> provider adapter (OpenAI-compat / Anthropic / Gemini)
                                      │  {"action":"hold|release","state":...,"for":N}
                                      v
                        adb input motionevent DOWN/UP  ──> phone
                                      │
                        CSV log + optional frame dumps + live GUI preview
```

## Quick start

```bash
pip install -r harness/requirements.txt        # requests + Pillow (tkinter is stdlib)

# GUI (Linux / macOS / Windows)
python3 harness/gui.py

# or CLI
python3 harness/gd_harness.py --dry --max-ticks 5
```

1. Connect the phone (USB debugging on), open **Geometry Dash**, start a level
   (**Practice mode** recommended — the harness never navigates menus and never
   leaves GD).
2. In the GUI: pick a provider, enter base URL + model (+ API key if cloud),
   press **Test connection**, then **Start**.
3. **Stop** (or Esc) releases the touch immediately; the touch is always
   released on exit.

## Any model

Three provider families, selectable in the GUI or with `--provider`:

| Provider | What it covers | Base URL examples | API key env |
|---|---|---|---|
| `openai` | anything speaking `/chat/completions` | `http://127.0.0.1:9932/v1` (llama.cpp), `http://localhost:11434/v1` (Ollama), `https://openrouter.ai/api/v1`, `https://api.groq.com/openai/v1`, `https://api.openai.com/v1`, `https://api.deepseek.com/v1`, ... | `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`, ... |
| `anthropic` | Claude Messages API | `https://api.anthropic.com` | `ANTHROPIC_API_KEY` |
| `gemini` | Google Gemini generateContent | `https://generativelanguage.googleapis.com` | `GEMINI_API_KEY` |

- The model just needs **vision**. Type its ID (or press **Fetch** / use
  `providers.list_models` via the GUI button) to pick from the endpoint's list.
- Keys come from the GUI field, `--api-key`, or env vars
  (`GD_HARNESS_API_KEY` works for every provider; each provider's usual env
  var is tried next). Local endpoints need no key. The GUI only writes the
  key to `config.json` if "Remember key (plain text)" is ticked.
- The adapters are **forgiving**: streaming SSE is used where available and
  falls back to JSON; if an endpoint rejects `stream_options`,
  `chat_template_kwargs`, `temperature`, `max_tokens` (renamed to
  `max_completion_tokens`) or `stream`, the request is adjusted and retried
  automatically.
- **Thinking toggle** ("Disable thinking"): sends
  `chat_template_kwargs.enable_thinking=false` to OpenAI-compatible endpoints
  (essential for local Qwen3.x — otherwise it thinks out loud for 40–90 s per
  tick) and `thinkingConfig.thinkingBudget=0` to Gemini. Turn it off for
  providers that dislike extra fields — or leave it on; the adapter drops the
  field automatically on a 400.

## GUI tour (`harness/gui.py`)

- **Model card** — provider, base URL, model (editable combobox with
  **Fetch**), API key (+ Show / Remember), timeout, max tokens, temperature,
  thinking toggle, **Test connection** (sends a tiny synthetic image and checks
  the reply).
- **Game & loop card** — device (auto-detected via `adb devices`, **Refresh**),
  tap X/Y, frame width, tick delay, max ticks, Dry run (no touch), Save frames,
  OCR progress, Stop on complete.
- **Live view** — the exact frame sent to the model, the decision
  (`HOLD`/`RELEASE`, state, why), and stats: ticks, attempts, progress,
  latency, cumulative tokens.
- **Decisions log** — colour-coded tick lines + API errors + run summary, with
  the CSV/frames path in the status bar.
- Shortcuts: `Ctrl+Enter` start, `Esc` stop.
- Everything persists to `harness/config.json`. The engine runs in a worker
  thread; the UI only polls a queue every 50 ms, so it stays responsive even
  while a slow model call is in flight.
- Use `--config path.json` on both GUI and CLI to keep separate profiles.

## CLI (`harness/gd_harness.py`)

Settings come from `config.json` and are overridden by flags (overrides are
in-memory only):

```bash
# local llama.cpp Qwen3.5-9B (config default)
python3 harness/gd_harness.py

# OpenRouter
python3 harness/gd_harness.py --provider openai \
  --base-url https://openrouter.ai/api/v1 --model qwen/qwen3-vl-30b-a3b-instruct

# Anthropic / Gemini
python3 harness/gd_harness.py --provider anthropic --model claude-sonnet-4-5
python3 harness/gd_harness.py --provider gemini --model gemini-2.5-flash

# other flags
--api-key K --timeout 60 --max-tokens 48 --temperature 0.15 --thinking on|off
--serial SERIAL --touch-backend auto|motionevent|swipe
--tick S --max-ticks N --width PX --quality Q --tap-x X --tap-y Y
--dry --ocr --save-frames --no-stop-on-complete --outdir DIR --config FILE
```

## Cross-platform notes

- **adb** is located via `ADB` env var, `PATH`, or common install locations
  (Android SDK, Homebrew, Snap, `C:\platform-tools`, ...).
- **Windows**: child processes are spawned with `CREATE_NO_WINDOW` so the GUI
  never flashes consoles; DPI awareness is enabled for crisp text.
- **Linux**: Tkinter ships separately — `sudo apt install python3-tk`.
- **macOS**: python.org builds include Tk; `brew install android-platform-tools`
  for adb.
- `serve_model.sh` (local llama.cpp launcher, port 9932) is a bash script for
  Linux/macOS; on Windows run the equivalent `llama-server.exe` flags listed in
  the script.

## Decision protocol (what the model must do)

One short system prompt + one context line + one downscaled JPEG per tick,
stateless (no chat history, so prefill stays small). The model answers one
JSON object:

```json
{"action": "hold|release", "state": "playing|dead|complete|menu", "for": 1}
```

- `action` — the only input GD has. `hold` = cube jumps / ship thrusts /
  wave dives up; `release` = falls.
- `state` — self-reported; `complete` stops the run (if "Stop on complete").
- `for` — how many ticks this action stays safe; the engine skips the LLM for
  the remaining ticks ("planned" rows) and watches the screen flash heuristic
  for deaths meanwhile.
- Fail-safes: JSON extraction + one "reply with ONLY the JSON object" retry;
  invalid JSON repeats the last action; API errors release the touch, retry
  once if transient, and stop the run after 3 consecutive failures. The touch
  is always released on death, error, stop and exit.

## Files

| File | Role |
|---|---|
| `gui.py` | Tkinter GUI (cross-platform, stdlib only) |
| `gd_harness.py` | CLI |
| `engine.py` | shared run loop (`HarnessEngine`, `RunConfig`, CSV) |
| `brain.py` | decision logic, JSON parsing, retries, connection test, cancel |
| `providers.py` | OpenAI-compatible / Anthropic / Gemini adapters + model list |
| `adb.py` | cross-platform adb discovery/execution |
| `perceive.py` | screencap, JPEG downscale, flash death heuristic, OCR |
| `hands.py` | `motionevent` hold/release (+ swipe fallback), `NullTouch` for dry |
| `prompts.py` | system prompt + per-tick context template |
| `settings.py` | `config.json` defaults/load/save |
| `serve_model.sh` | local llama.cpp launcher (port 9932) |
| `tests/` | offline test-suite + mock provider + GUI smoke test |

## Tests

```bash
python3 harness/tests/test_all.py      # 30 tests, mock provider, no phone/network
python3 harness/tests/gui_smoke.py     # live GUI + dry run on a connected phone
```

## Performance notes (RTX 3060 6 GB, 16-core CPU)

- A local 9B on CPU is ~8–12 s/tick idle (prefill ~35 tok/s, decode ~4–5 tok/s);
  cloud providers are typically ~0.5–3 s/tick. The `for` planning field
  amortizes slow models by skipping LLM calls between safe ticks.
- Capture is ~1 s (`adb exec-out screencap -p`, already landscape 2400x1080);
  frame width default 640 → lower it for fewer vision tokens.
- Don't run the local 9B and the 35B session model at the same time on this
  14 GB machine — both together exhaust RAM/swap.
