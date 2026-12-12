import math
import numpy as np


class LateralController:

    def __init__(
        self,
        kp=1.0,
        ki=0.05,
        kd=0.15,
        dt=0.05
    ):

        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.dt = dt

        self.reset()

    def reset(self):

        self.integral = 0.0
        self.previous_error = None
        self.previous_steer = 0.0

    def run_step(self, transform, waypoint):

        position = transform.location
        target = waypoint.transform.location

        dx = target.x - position.x
        dy = target.y - position.y

        desired_yaw = math.atan2(dy, dx)

        current_yaw = math.radians(
            transform.rotation.yaw
        )

        error = desired_yaw - current_yaw

        error = math.atan2(
            math.sin(error),
            math.cos(error)
        )

        self.integral = float(np.clip(
            self.integral + error * self.dt,
            -1.0, 1.0
        ))

        derivative = 0.0

        if self.previous_error is not None:

            derivative = (
                error - self.previous_error
            ) / self.dt

        steer = (
            self.kp * error
            + self.ki * self.integral
            + self.kd * derivative
        )

        steer = np.clip(steer, -1.0, 1.0)

        steer = np.clip(
            steer,
            self.previous_steer - 0.1,
            self.previous_steer + 0.1
        )

        self.previous_error = error
        self.previous_steer = float(steer)

        return float(steer)
