"""Prompt templates for the GD harness.

Design goal: make the model's job as trivial as possible AND keep the prompt
short, because every prompt token costs prefill time on CPU inference.
Geometry Dash has exactly ONE input (touch hold / release), so the action
space is two words. The model only has to say which one, plus whether the
run is still alive, and optionally how many ticks the action is safe for.
"""

SYSTEM_PROMPT = """\
Geometry Dash, landscape phone. Your icon auto-runs right; it never steers.
ONE control: HOLD the screen or RELEASE it.
HOLD: cube jumps/flaps; ship, UFO, wave thrust up; robot jumps higher; ball
flips gravity at surfaces; spider teleports to nearest surface.
RELEASE: icon falls or dives.
Read the screenshot: your icon is at a fixed x (left third); the world
scrolls; spikes/blocks/walls kill on contact; top-center bar shows progress.
Look at what arrives in the next moment and pre-hold or pre-release for it.
Short taps for single jumps, long holds for corridors.
Reply with EXACTLY one JSON object, no prose:
{"action":"hold|release","state":"playing|dead|complete|menu","for":1}
"for" = how many upcoming frames this action stays safe (1 if unsure).
"state" = playing|dead (death anim)|complete (level finished)|menu.
"""

# Per-tick user message: one compact line of continuity context. The frame
# is attached separately by brain.decide(). Kept stateless on purpose (no
# chat history) so prefill stays tiny/fast.
USER_TEMPLATE = "tick={tick} t={t:.1f}s last={last} att={attempts}"