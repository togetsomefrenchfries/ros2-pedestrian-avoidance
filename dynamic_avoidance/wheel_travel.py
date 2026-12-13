"""Planar wheel increments with a separate heading measurement."""
import math


def midpoint(a, b):
    return a + .5 * math.remainder(b - a, 2 * math.pi)


class WheelTravel:
    def __init__(self):
        self.previous = None
        self.x = self.y = 0.

    def update(self, x, y, wheel_heading, heading):
        if self.previous is not None:
            px, py, pw, ph = self.previous
            # Signed projection preserves reverse motion and rejects lateral noise.
            w = midpoint(pw, wheel_heading)
            ds = (x - px) * math.cos(w) + (y - py) * math.sin(w)
            h = midpoint(ph, heading)
            self.x += ds * math.cos(h)
            self.y += ds * math.sin(h)
        self.previous = (x, y, wheel_heading, heading)
        return self.x, self.y
