"""Per-frame judgement, then time-window rules that decide when to warn or alarm.

judge_frame() looks at ONE frame and returns OK / WARNING / DANGER / NO_BABY.
TimeWindowMonitor turns a stream of frames into OK / WARNING / ALARM / NO_BABY, so one bad frame never
triggers an alarm. Each rule fires when its condition holds in at least `on_ratio` of the frames of
its window and clears when that share drops below `clear_ratio`.

| Rule                       | Frame condition                        | Level   |
| danger_seconds             | stomach or face covered (DANGER frame) | ALARM   |
| face_missing_seconds       | infant found, but no face visible      | ALARM   |
| warning_seconds            | hazard object near infant, or side     | WARNING |
The face rule needs the face model (models.face) and alarm.face_rule: true; it is off by default
(see README: on our test photos it adds more false alarms than it catches).

Rules and SafetyMonitor at the end of this file are the original rules of the three-model monitor
(src/main.py: face detector, pillow detector, 3-class posture); they are kept unchanged for it.
"""
from collections import deque
from dataclasses import dataclass, field

from utils import HAZARD_OBJECTS, near

OK, WARNING, DANGER, ALARM, NO_BABY = "OK", "WARNING", "DANGER", "ALARM", "NO_BABY"


@dataclass
class FrameState:
    level: str = OK
    reasons: list = field(default_factory=list)


def judge_frame(baby_box, posture_probs, objects, cfg):
    """Instantaneous judgement for ONE frame (no smoothing).

    posture_probs: {class: prob} or None;  objects: [(class, conf, box)]
    """
    th = cfg["thresholds"]
    if baby_box is None:
        return FrameState(NO_BABY, ["baby not found"])
    reasons, level = [], OK
    if posture_probs:
        if posture_probs.get("stomach", 0) >= th["stomach_prob"]:
            reasons.append(f"stomach sleeping ({posture_probs['stomach']:.0%})")
            level = DANGER
        if posture_probs.get("face_covered", 0) >= th["face_covered_prob"]:
            reasons.append(f"face covered ({posture_probs['face_covered']:.0%})")
            level = DANGER
        if level == OK and cfg["alarm"]["side_is_warning"] and posture_probs.get("side", 0) >= 0.5:
            reasons.append("side sleeping")
            level = WARNING
    for cls, conf, box in objects:
        if cls in HAZARD_OBJECTS and near(box, baby_box, th["object_near_baby_margin"]):
            reasons.append(f"{cls} near baby")
            if level == OK:
                level = WARNING
    return FrameState(level, reasons)


class TimeWindowMonitor:
    """Time-window rules over judge_frame() output, configured in config.yaml (main.py and the web app).
    Time comes from the caller (video time or wall clock), so the rules behave the same at any frame rate."""

    def __init__(self, cfg):
        a = cfg["alarm"]
        self.windows = {"danger": a["danger_seconds"], "face_missing": a["face_missing_seconds"],
                        "warning": a["warning_seconds"]}
        self.on, self.off = a["on_ratio"], a["clear_ratio"]
        self.face_rule = a.get("face_rule", False)
        self.keep = max(self.windows.values()) + 1.0
        self.hist = {k: deque() for k in self.windows}
        self.active = dict.fromkeys(self.windows, False)
        self.reasons = {"danger": [], "warning": []}
        self.t0 = None

    def _push(self, key, t, value):
        d = self.hist[key]
        d.append((t, bool(value)))
        while d and t - d[0][0] > self.keep:
            d.popleft()

    def _rule(self, key, t):
        """Updates and returns whether a rule is firing, with hysteresis."""
        duration = self.windows[key]
        if t - self.t0 < duration:                       # not enough video seen yet
            return False
        window = [v for ts, v in self.hist[key] if t - ts <= duration]
        share = sum(window) / len(window) if window else 0.0
        if not self.active[key] and share >= self.on:
            self.active[key] = True
        elif self.active[key] and share < self.off:
            self.active[key] = False
        return self.active[key]

    def update(self, t, state, face_found=None):
        """t: seconds. state: FrameState from judge_frame. face_found: True/False, or None without a face model.
        Returns (level, reasons)."""
        if self.t0 is None:
            self.t0 = t
        baby = state.level != NO_BABY or bool(face_found)
        self._push("danger", t, state.level == DANGER)
        self._push("warning", t, state.level in (WARNING, DANGER))
        self._push("face_missing", t, face_found is False and baby)
        if state.level == DANGER:
            self.reasons["danger"] = state.reasons
        if state.level in (WARNING, DANGER):
            self.reasons["warning"] = state.reasons

        level, reasons = OK, []
        if self._rule("danger", t):
            level, reasons = ALARM, list(self.reasons["danger"])
        if self.face_rule and face_found is not None and self._rule("face_missing", t):
            level = ALARM
            reasons.append(f"no face visible for {self.windows['face_missing']:g}s")
        if self._rule("warning", t) and level == OK:
            level, reasons = WARNING, list(self.reasons["warning"])
        if level == OK and not baby:
            level = NO_BABY
        return level, reasons


# ---------- Original rules of the three-model monitor (src/main.py) ----------

@dataclass
class Rules:
    face_missing_s: float = 5.0     # no face for this long -> ALARM
    danger_posture_s: float = 5.0   # 'dangerous' posture for this long -> ALARM
    warning_posture_s: float = 5.0  # 'warning' posture for this long -> WARNING
    pillow_s: float = 1.0           # pillow seen for this long -> WARNING (0 = immediately)
    ratio: float = 0.8              # share of frames in the window that must be true; tolerates flicker
    # The posture model flickers between classes (and gives None when unsure), so a really
    # dangerous posture is often seen in fewer than 80% of frames, so 0.8 never fires.
    # Lower bar for this one rule: a missed danger is worse than a false alarm.
    danger_ratio: float = 0.6


class SafetyMonitor:
    """Turns per-frame model outputs into OK / WARNING / ALARM using time windows."""

    def __init__(self, rules=None):
        self.rules = rules or Rules()
        r = self.rules
        self.keep = max(r.face_missing_s, r.danger_posture_s, r.warning_posture_s, r.pillow_s) + 1.0
        self.hist = {k: deque() for k in ("face_missing", "dangerous", "warning", "pillow")}
        self.t0 = None

    def _push(self, key, t, value):
        d = self.hist[key]
        d.append((t, bool(value)))
        while d and t - d[0][0] > self.keep:
            d.popleft()

    def _sustained(self, key, t, duration, ratio=None):
        """True if the condition held for at least `ratio` (default Rules.ratio) of the last `duration` seconds."""
        if self.t0 is None or t - self.t0 < duration:      # not enough video seen yet
            return False
        window = [v for ts, v in self.hist[key] if t - ts <= duration]
        return bool(window) and sum(window) / len(window) >= (self.rules.ratio if ratio is None else ratio)

    def update(self, t, face_found, posture, pillow_found):
        """t: time in seconds. posture: 'dangerous' | 'warning' | 'safe' | None (unknown).
        Returns (level, reasons)."""
        if self.t0 is None:
            self.t0 = t
        r = self.rules
        self._push("face_missing", t, not face_found)
        self._push("dangerous", t, posture == "dangerous")
        self._push("warning", t, posture == "warning")
        self._push("pillow", t, pillow_found)

        level, reasons = OK, []
        if self._sustained("face_missing", t, r.face_missing_s):
            level = ALARM
            reasons.append(f"no face for {r.face_missing_s:g}s")
        if self._sustained("dangerous", t, r.danger_posture_s, r.danger_ratio):
            level = ALARM
            reasons.append(f"dangerous posture for {r.danger_posture_s:g}s")
        if self._sustained("warning", t, r.warning_posture_s):
            if level != ALARM:
                level = WARNING
            reasons.append(f"warning posture for {r.warning_posture_s:g}s")
        if self._sustained("pillow", t, r.pillow_s):
            if level != ALARM:
                level = WARNING
            reasons.append("pillow detected")
        return level, reasons


if __name__ == "__main__":
    # Self-test: simulated video at 10 fps, no models or camera needed.
    def simulate(name, seconds, expect, face=True, posture="safe", pillow=False):
        monitor = SafetyMonitor()
        level = OK
        for i in range(int(seconds * 10)):
            f = face(i) if callable(face) else face
            p = posture(i) if callable(posture) else posture
            level, _ = monitor.update(i / 10, f, p, pillow)
        status = "ok  " if level == expect else "FAIL"
        print(f"[{status}] {name}: got {level}, expected {expect}")
        assert level == expect

    simulate("normal for 10 s", 10, OK)
    simulate("face missing 4 s", 4, OK, face=False)
    simulate("face missing 6 s", 6, ALARM, face=False)
    simulate("face seen in 1 of 10 frames, 6 s (flicker)", 6, ALARM, face=lambda i: i % 10 == 0)
    simulate("face seen in half the frames, 6 s", 6, OK, face=lambda i: i % 2 == 0)
    simulate("dangerous posture 4 s", 4, OK, posture="dangerous")
    simulate("dangerous posture 6 s", 6, ALARM, posture="dangerous")
    flicker = lambda share: (lambda i: "dangerous" if i % 10 < share else None)
    simulate("dangerous in 7 of 10 frames, 6 s (model flicker)", 6, ALARM, posture=flicker(7))
    simulate("dangerous in 5 of 10 frames, 6 s", 6, OK, posture=flicker(5))
    simulate("warning posture 6 s", 6, WARNING, posture="warning")
    simulate("pillow 2 s", 2, WARNING, pillow=True)
    simulate("pillow 0.5 s", 0.5, OK, pillow=True)
    simulate("warning posture + no face 6 s", 6, ALARM, face=False, posture="warning")
    print("All tests passed.")