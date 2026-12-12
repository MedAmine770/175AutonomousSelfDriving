import math
import numpy as np


class SafetyMetrics:

    @staticmethod
    def time_to_collision(
        relative_position,
        relative_velocity,
        collision_radius=3.0,
        max_ttc=10.0
    ):

        p = np.asarray(
            relative_position,
            dtype=np.float64
        )

        v = np.asarray(
            relative_velocity,
            dtype=np.float64
        )

        a = float(np.dot(v, v))
        b = float(2.0 * np.dot(p, v))

        c = float(
            np.dot(p, p) - collision_radius ** 2
        )

        if c <= 0:
            return 0.0

        if a < 1e-8 or b >= 0:
            return max_ttc

        discriminant = b * b - 4.0 * a * c

        if discriminant < 0:
            return max_ttc

        ttc = (
            -b - math.sqrt(discriminant)
        ) / (2.0 * a)

        if ttc < 0:
            return max_ttc

        return min(ttc, max_ttc)
