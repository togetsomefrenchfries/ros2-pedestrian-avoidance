"""Planar wheel increments with a separate heading measurement."""
import math


def midpoint(a, b):
    return a + .5 * math.remainder(b - a, 2 * math.pi)


def wheel_increment(previous, current):
    """Project the wheel odometry chord onto its midpoint heading."""
    px, py, pw = previous
    x, y, w = current
    mid = midpoint(pw, w)
    ds = (x - px) * math.cos(mid) + (y - py) * math.sin(mid)
    return ds, math.remainder(w - pw, 2 * math.pi)


class WheelTravel:
    def __init__(self):
        self.previous = None
        self.x = self.y = 0.

    def update(self, x, y, wheel_heading, heading):
        if self.previous is not None:
            ds, _ = wheel_increment(self.previous[:3], (x, y, wheel_heading))
            h = midpoint(self.previous[3], heading)
            self.x += ds * math.cos(h)
            self.y += ds * math.sin(h)
        self.previous = (x, y, wheel_heading, heading)
        return self.x, self.y
