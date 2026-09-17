# Jeff's Modifier Dictionary
#
# Fork: adds a true hold/release path for the F/R/P/B (Ctrl/Shift/Super/Alt)
# modifier layer, driven directly through a dedicated evdev/uinput device,
# so e.g. holding the Alt+Tab stroke keeps Alt held down across repeated Tab
# taps -- needed for the OS's Alt-Tab switcher to stay open and let you cycle
# through more than the last two windows.
#
# The original behavior returns "{#alt(tab)}" for every firing of that
# stroke. Plover's key-combo meta is atomic (press mod, tap key, release
# mod, all in one call), so replaying it on every repeat releases Alt every
# time, closing the switcher immediately -- exactly the reported symptom.
#
# This fork keeps every ordinary single-tap stroke completely unchanged
# (falls straight through to the original "{#...}" combo). It only engages
# the direct-hold path once it observes the specific gesture that Plover's
# machine driver uses to generate repeats: tap the chord once (fires
# normally), then re-press and hold the *same* chord again shortly after.
# That's what plover.cfg's `double_tap_repeat` option actually means -- a
# plain hold from rest does not repeat on its own; see
# plover/machine/plover_hid.py's `run()` for the mechanics. Relevant
# plover.cfg [Plover HID] settings this depends on:
#   first_up_chord_send = True
#   double_tap_repeat   = True
#   repeat_delay_ms     = 200
#   repeat_interval_ms  = 30
#
# Falls back to the original behavior untouched if evdev isn't importable
# (e.g. on macOS/Windows), or for any key this fork doesn't know how to
# drive directly, or for chords combining more than one modifier.

import re
import threading
import time

try:
    from evdev import UInput, ecodes
    from evdev.util import find_ecodes_by_regex
    _EVDEV_AVAILABLE = True
except Exception:
    _EVDEV_AVAILABLE = False

LONGEST_KEY = 1

STROKE_MAP = {
    # Fingerspelling.
    "A": "a",
    "PW": "b",
    "KR": "c",
    "TK": "d",
    "E": "e",
    "TP": "f",
    "TKPW": "g",
    "H": "h",
    "EU": "i",
    "SKWR": "j",
    "K": "k",
    "HR": "l",
    "PH": "m",
    "TPH": "n",
    "O": "o",
    "P": "p",
    "KW": "q",
    "R": "r",
    "S": "s",
    "T": "t",
    "U": "u",
    "SR": "v",
    "W": "w",
    "KP": "x",
    "KWR": "y",
    "STKPW": "z",

    # Navigation layer
    "PL": "up",
    "KL": "left",
    "WL": "down",
    "RL": "right",
    "TPHL": "page_up",
    "KWRL": "page_down",
    "TKL": "home",
    "HRL": "end",
    "TL": "backspace",
    "HL": "delete",

    # Keys layer
    "TKUL": "escape",
    "HRUL": "tab",
    "HUL": "quoteright",
    "WRUL": "space",
    "WHRUL": "return",
    "KPUL": "slash",
    "TWUL": "backslash",
    "PHUL": "minus",
    "TKPWUL": "equal",
    "KUL": "period",
    "WUL": "comma",
    "KWUL": "semicolon",
    "PUL": "plus",
    "TPHUL": "braceleft",
    "KWRUL": "braceright",

    # Number layer
    "EUL": "0",
    "REUL": "1",
    "WEUL": "2",
    "WREUL": "3",
    "KEUL": "4",
    "KREUL": "5",
    "KWEUL": "6",
    "KWREUL": "7",
    "SEUL": "8",
    "SREUL": "9",

    "PEUL": "KP_0",
    "PREUL": "KP_1",
    "PWEUL": "KP_2",
    "PWREUL": "KP_3",
    "KPEUL": "KP_4",
    "KPREUL": "KP_5",
    "KPWEUL": "KP_6",
    "KPWREUL": "KP_7",
    "SPEUL": "KP_8",
    "SPREUL": "KP_9",

    "TPREUL": "F1",
    "TPWEUL": "F2",
    "TPWREUL": "F3",
    "TKPEUL": "F4",
    "TKPREUL": "F5",
    "TKPWEUL": "F6",
    "TKPWREUL": "F7",
    "STPEUL": "F8",
    "STPREUL": "F9",
    "STPWEUL": "F10",
    "STPWREUL": "F11",
    "STKPEUL": "F12",
    "STKPREUL": "F13",
    "STKPWEUL": "F14",
    "STKPWREUL": "F15",
}

PARTS_MATCHER = re.compile(
    r'(S?T?K?P?W?H?R?)(A?O?)([-*]?)(E?U?)(F?R?P?B?)(L?)TZ'
)

# --- Direct hold/release support -------------------------------------------

# How long to wait, after a chord's first tap fires normally, for the same
# chord to come back around as a genuine double_tap_repeat before we give up
# on ever treating it as a hold. Generous relative to repeat_delay_ms (200ms).
_REPEAT_ARM_WINDOW_S = 0.4

# How long to wait between confirmed repeats before assuming the chord was
# actually released and letting go of the modifier. Generous relative to
# repeat_interval_ms (30ms).
_RELEASE_TIMEOUT_S = 0.1

_BASE_KEY_ALIASES = {
    "return": "ENTER",
    "escape": "ESC",
    "period": "DOT",
}

if _EVDEV_AVAILABLE:
    _MODIFIER_CODES = {
        "F": ecodes.KEY_LEFTCTRL,
        "R": ecodes.KEY_LEFTSHIFT,
        "P": ecodes.KEY_LEFTMETA,
        "B": ecodes.KEY_LEFTALT,
    }
else:
    _MODIFIER_CODES = {}

_base_key_cache = {}


def _resolve_evdev_key(name):
    """Map a STROKE_MAP value (e.g. 'tab', 'page_up', 'KP_4') to an evdev
    KEY_* code, or None if this fork doesn't know how to drive it directly
    (the caller should fall back to the original atomic combo in that case).
    """
    if not _EVDEV_AVAILABLE:
        return None
    name = name.strip()
    if name in _base_key_cache:
        return _base_key_cache[name]
    canonical = _BASE_KEY_ALIASES.get(name, name.upper().replace("_", ""))
    code = getattr(ecodes, "KEY_" + canonical, None)
    _base_key_cache[name] = code
    return code


class _HoldManager:
    """Tracks the one modifier chord (if any) currently being genuinely held,
    and drives a dedicated virtual keyboard device directly so the modifier
    can stay down across multiple strokes -- something the "{#...}" key-combo
    meta cannot do, since each call to it is a fully self-contained, balanced
    press-then-release.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._ui = None
        self._modifier_code = None
        self._held = False
        self._release_timer = None
        self._last_chord = None
        self._last_modifier = None
        self._last_time = 0.0

    def _get_device(self):
        if self._ui is None:
            self._ui = UInput(find_ecodes_by_regex(r"KEY_.*"), name="jeff-modifiers-hold")
        return self._ui

    def _cancel_release_timer(self):
        if self._release_timer is not None:
            self._release_timer.cancel()
            self._release_timer = None

    def _release_locked(self):
        self._cancel_release_timer()
        if self._held and self._modifier_code is not None:
            ui = self._get_device()
            ui.write(ecodes.EV_KEY, self._modifier_code, 0)
            ui.syn()
        self._held = False
        self._modifier_code = None

    def _arm_release_timer(self):
        self._cancel_release_timer()
        timer = threading.Timer(_RELEASE_TIMEOUT_S, self._on_release_timeout)
        timer.daemon = True
        self._release_timer = timer
        timer.start()

    def _on_release_timeout(self):
        with self._lock:
            self._release_locked()

    def handle(self, chord, modifier_letter, base_name):
        """Returns '' if this stroke was fully handled via direct hold/tap
        key events, or None if the caller should fall back to the original
        atomic "{#modifier(key)}" combo (ordinary single taps included).
        """
        code = _resolve_evdev_key(base_name)
        modifier_code = _MODIFIER_CODES.get(modifier_letter)
        if code is None or modifier_code is None:
            return None

        now = time.monotonic()
        with self._lock:
            is_confirmed_repeat = (
                self._held
                and self._modifier_code == modifier_code
                and chord == self._last_chord
            )
            is_first_repeat = (
                not self._held
                and chord == self._last_chord
                and modifier_letter == self._last_modifier
                and (now - self._last_time) < _REPEAT_ARM_WINDOW_S
            )

            self._last_chord = chord
            self._last_modifier = modifier_letter
            self._last_time = now

            if is_confirmed_repeat:
                ui = self._get_device()
                ui.write(ecodes.EV_KEY, code, 1)
                ui.write(ecodes.EV_KEY, code, 0)
                ui.syn()
                self._arm_release_timer()
                return ''

            if is_first_repeat:
                # The same chord fired again shortly after its first tap:
                # this is Plover's double_tap_repeat kicking in. Switch to a
                # genuine hold instead of replaying the atomic combo.
                if self._held:
                    self._release_locked()
                ui = self._get_device()
                ui.write(ecodes.EV_KEY, modifier_code, 1)
                ui.syn()
                ui.write(ecodes.EV_KEY, code, 1)
                ui.write(ecodes.EV_KEY, code, 0)
                ui.syn()
                self._modifier_code = modifier_code
                self._held = True
                self._arm_release_timer()
                return ''

            # A new, standalone chord. If a previous hold is still (stuck)
            # active, let it go before handling this one normally.
            if self._held:
                self._release_locked()

        return None


_hold_manager = _HoldManager()

# --- End direct hold/release support ----------------------------------------


def lookup(chord):
    if len(chord) != 1:
        raise KeyError

    stroke = chord[0]
    match = PARTS_MATCHER.fullmatch(stroke)
    if not match:
        raise KeyError

    (keys, vowels1, separator, vowels2, modifiers, layer) = match.groups()
    pattern = keys + vowels1 + vowels2 + layer

    result = STROKE_MAP.get(pattern)
    if not result:
        return ' '

    active_modifiers = [m for m in "FRPB" if m in modifiers]
    if len(active_modifiers) == 1:
        handled = _hold_manager.handle(chord, active_modifiers[0], result)
        if handled is not None:
            return handled

    if "F" in modifiers:
        result = "control(%s)" % result
    if "R" in modifiers:
        result = "shift(%s)" % result
    if "P" in modifiers:
        result = "super(%s)" % result
    if "B" in modifiers:
        result = "alt(%s)" % result

    return "{#%s}" % result
