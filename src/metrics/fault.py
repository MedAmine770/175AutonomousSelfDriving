import math


class FaultClassifier:

    @staticmethod
    def snapshot(env):

        result = {}
        snapshot = env.world.get_snapshot()

        for vehicle in [env.ego] + env.traffic.vehicles:

            actor = snapshot.find(vehicle.id)

            if actor is None:
                continue

            t = actor.get_transform()
            v = actor.get_velocity()

            result[vehicle.id] = (
                t.location.x,
                t.location.y,
                math.radians(t.rotation.yaw),
                v.x,
                v.y
            )

        return result

    @staticmethod
    def classify(before, ego_id, other_id, red_violation):

        if red_violation:
            return "ego_fault"

        if ego_id not in before or other_id not in before:
            return "unknown"

        ex, ey, yaw, evx, evy = before[ego_id]
        ox, oy, other_yaw, ovx, ovy = before[other_id]

        dx = ox - ex
        dy = oy - ey

        longitudinal = dx * math.cos(yaw) + dy * math.sin(yaw)
        lateral = -dx * math.sin(yaw) + dy * math.cos(yaw)

        heading = other_yaw - yaw

        heading = abs(math.atan2(
            math.sin(heading),
            math.cos(heading)
        ))

        ego_speed = math.hypot(evx, evy)
        other_speed = math.hypot(ovx, ovy)

        if heading < math.radians(30) and abs(lateral) < 2.0:

            if longitudinal > 0 and ego_speed > other_speed + 0.5:
                return "ego_fault"

            if longitudinal < 0 and other_speed > ego_speed + 0.5:
                return "other_fault"

        return "unknown"
