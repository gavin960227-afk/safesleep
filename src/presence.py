"""Alarm when a baby who was on the bed is no longer detected (web app only).

The camera can't tell "covered by a blanket" from "picked up", so it always
alarms unless the parent pressed "Leaving with baby" (which calls reset()).
An empty bed stays quiet: the alarm is only armed once a baby has really been
there, not after one false detection.

Self-test: python src/presence.py
"""
from collections import deque


class BabyPresence:
    def __init__(self, missing_s=5.0, arm_s=3.0, arm_ratio=0.5, missing_ratio=0.8):
        self.missing_s = missing_s          # not detected for this long -> alarm
        self.arm_s = arm_s                  # watch this long before arming...
        self.arm_ratio = arm_ratio          # ...and the baby must be in this share of the frames
        self.missing_ratio = missing_ratio  # share of frames without the baby (tolerates flicker)
        self.window_s = missing_s / missing_ratio   # so a baby who vanishes completely alarms at missing_s
        self.reset()

    def reset(self):
        """Parent took the baby out: quiet until a baby is seen on the bed again."""
        self.armed = False
        self.clear_history()

    def clear_history(self):
        """Camera restarted: forget old frames, but still remember that a baby was there."""
        self.t0 = None
        self.hist = deque()

    def _seen_share(self, t, duration):
        window = [seen for ts, seen in self.hist if t - ts <= duration]
        return sum(window) / len(window)

    def update(self, t, seen):
        """t: seconds. seen: baby or face detected in this frame. True = sound the alarm."""
        if self.t0 is None:
            self.t0 = t
        self.hist.append((t, bool(seen)))
        while t - self.hist[0][0] > max(self.window_s, self.arm_s) + 1.0:
            self.hist.popleft()
        if not self.armed:
            self.armed = t - self.t0 >= self.arm_s and self._seen_share(t, self.arm_s) >= self.arm_ratio
        return (self.armed and t - self.t0 >= self.window_s
                and 1 - self._seen_share(t, self.window_s) >= self.missing_ratio)


if __name__ == "__main__":
    def alarm_time(seen, seconds, reset_at=None):
        """Simulate 10 fps; return the first second with an alarm (None = never)."""
        p = BabyPresence()
        for i in range(int(seconds * 10)):
            if reset_at is not None and i == int(reset_at * 10):
                p.reset()
            if p.update(i / 10, seen(i / 10)):
                return i / 10
        return None

    def check(name, got, ok):
        print(f"[{'ok  ' if ok else 'FAIL'}] {name}: alarm at {got}")
        assert ok

    got = alarm_time(lambda t: t < 20, 40)
    check("baby 20 s, then gone", got, got is not None and 24.5 <= got <= 25.5)
    got = alarm_time(lambda t: t < 20 or t > 23, 40)
    check("gone for only 3 s", got, got is None)
    got = alarm_time(lambda t: t < 20, 90, reset_at=21)
    check("gone, Leave pressed", got, got is None)
    got = alarm_time(lambda t: t < 20 or 40 < t < 50, 90, reset_at=21)
    check("Leave, baby back at 40 s, gone at 50 s", got, got is not None and 54.5 <= got <= 55.5)
    got = alarm_time(lambda t: False, 60)
    check("empty bed", got, got is None)
    got = alarm_time(lambda t: int(t * 10) % 100 == 50, 60)
    check("empty bed, one false detection every 10 s", got, got is None)
    got = alarm_time(lambda t: int(t * 10) % 10 < 7, 60)
    check("baby detected in 7 of 10 frames", got, got is None)
    got = alarm_time(lambda t: t < 20 or int(t * 10) % 10 == 0, 40)
    check("covered, 1 false detection in 10 frames", got, got is not None)
    print("All tests passed.")
