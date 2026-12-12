import random

from agents.navigation.global_route_planner import GlobalRoutePlanner


class RoutePlanner:

    def __init__(self, world, resolution=2.0, seed=0):

        self.world = world
        self.map = world.get_map()
        self.rng = random.Random(seed)

        self.planner = GlobalRoutePlanner(
            self.map, resolution
        )

        self.route = []
        self.distances = []
        self.index = 0
        self.length = 0.0

        self.stop_waypoints = {}

        for light in world.get_actors().filter(
            "traffic.traffic_light*"
        ):

            for wp in light.get_stop_waypoints():

                key = (wp.road_id, wp.lane_id)

                self.stop_waypoints.setdefault(
                    key, []
                ).append(wp)

    def generate(self, min_length=150, max_length=300):

        points = self.map.get_spawn_points()

        for _ in range(2000):

            start, end = self.rng.sample(points, 2)

            direct_distance = start.location.distance(
                end.location
            )

            if not 60 <= direct_distance <= max_length:
                continue

            route = self.planner.trace_route(
                start.location, end.location
            )

            if len(route) < 2:
                continue

            distances = [0.0]
            junctions = set()

            for i, (wp, _) in enumerate(route):

                if wp.is_junction:
                    junctions.add(wp.get_junction().id)

                if i > 0:

                    previous = route[i - 1][0]

                    distances.append(
                        distances[-1]
                        + wp.transform.location.distance(
                            previous.transform.location
                        )
                    )

            length = distances[-1]

            if not min_length <= length <= max_length:
                continue

            if not 1 <= len(junctions) <= 3:
                continue

            matched_stops = 0

            for i, (wp, _) in enumerate(route):

                if distances[i] < 10.0:
                    continue

                if length - distances[i] < 10.0:
                    continue

                key = (wp.road_id, wp.lane_id)

                for stop in self.stop_waypoints.get(key, []):

                    distance = wp.transform.location.distance(
                        stop.transform.location
                    )

                    if distance <= 2.5:

                        matched_stops += 1
                        break

            if matched_stops == 0:
                continue

            self.route = route
            self.distances = distances
            self.length = length
            self.index = 0

            return start, end

        raise RuntimeError(
            "Could not generate a valid signalized route"
        )

    def update(self, location):

        old_progress = self.distances[self.index]

        end = min(
            self.index + 12,
            len(self.route)
        )

        best_index = min(
            range(self.index, end),
            key=lambda i: location.distance(
                self.route[i][0].transform.location
            )
        )

        self.index = best_index

        progress = self.distances[self.index]

        return max(0.0, progress - old_progress)

    def target(self, lookahead=4):

        index = min(
            self.index + lookahead,
            len(self.route) - 1
        )

        return self.route[index][0]

    def progress(self):

        return self.distances[self.index] / max(
            self.length, 1.0
        )

    def junction_distance(self):

        current = self.distances[self.index]

        for i in range(self.index, len(self.route)):

            if self.route[i][0].is_junction:

                return min(
                    60.0,
                    self.distances[i] - current
                )

        return 60.0

    def completed(self, location):

        destination = self.route[-1][0].transform.location

        return (
            self.progress() >= 0.97
            and location.distance(destination) < 4.0
        )
