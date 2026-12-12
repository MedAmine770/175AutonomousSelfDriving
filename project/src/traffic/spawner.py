import carla
import random


class TrafficManager:

    DENSITY = {
        "D0": 10,
        "D1": 30,
        "D2": 60
    }

    AGGRESSION = {
        "A0": (0.00, 10, 3.0, 0, 0, 0),
        "A1": (0.25, -10, 2.0, 5, 10, 0),
        "A2": (0.50, -30, 1.0, 15, 30, 2),
        "A3": (0.75, -50, 0.5, 30, 60, 5)
    }

    def __init__(self, client, world, port=8000, seed=0):

        self.client = client
        self.world = world
        self.port = port
        self.rng = random.Random(seed)

        self.tm = client.get_trafficmanager(port)
        self.tm.set_synchronous_mode(True)
        self.tm.set_random_device_seed(seed)

        self.vehicles = []
        self.aggressive_ids = set()

    def configure_vehicle(self, vehicle, level):

        _, speed, distance, lights, lanes, ignore = (
            self.AGGRESSION[level]
        )

        self.tm.vehicle_percentage_speed_difference(
            vehicle, speed
        )

        self.tm.distance_to_leading_vehicle(
            vehicle, distance
        )

        self.tm.ignore_lights_percentage(vehicle, lights)
        self.tm.ignore_signs_percentage(vehicle, lights)

        self.tm.random_left_lanechange_percentage(
            vehicle, lanes
        )

        self.tm.random_right_lanechange_percentage(
            vehicle, lanes
        )

        self.tm.ignore_vehicles_percentage(vehicle, ignore)
        self.tm.auto_lane_change(vehicle, True)

    def spawn(self, density, aggression):

        self.destroy()

        count = self.DENSITY[density]
        fraction = self.AGGRESSION[aggression][0]

        blueprints = [
            bp for bp in
            self.world.get_blueprint_library().filter("vehicle.*")
            if bp.has_attribute("number_of_wheels")
            and int(bp.get_attribute("number_of_wheels")) == 4
        ]

        points = self.world.get_map().get_spawn_points()
        self.rng.shuffle(points)

        try:

            for point in points:

                if len(self.vehicles) >= count:
                    break

                bp = self.rng.choice(blueprints)

                if bp.has_attribute("role_name"):
                    bp.set_attribute("role_name", "npc")

                vehicle = self.world.try_spawn_actor(bp, point)

                if vehicle is not None:
                    self.vehicles.append(vehicle)

            if len(self.vehicles) != count:
                raise RuntimeError(
                    f"Expected {count} NPCs, "
                    f"spawned {len(self.vehicles)}"
                )

            aggressive_count = int(count * fraction + 0.5)

            self.aggressive_ids = {
                vehicle.id for vehicle in self.rng.sample(
                    self.vehicles, aggressive_count
                )
            }

            for vehicle in self.vehicles:

                vehicle.set_autopilot(True, self.port)

                level = (
                    aggression
                    if vehicle.id in self.aggressive_ids
                    else "A0"
                )

                self.configure_vehicle(vehicle, level)

            self.world.tick()

            return {
                "density": density,
                "aggression": aggression,
                "total": len(self.vehicles),
                "aggressive": len(self.aggressive_ids),
                "calm": (
                    len(self.vehicles)
                    - len(self.aggressive_ids)
                )
            }

        except Exception:
            self.destroy()
            raise

    def destroy(self):

        commands = [
            carla.command.DestroyActor(vehicle.id)
            for vehicle in self.vehicles
            if vehicle.is_alive
        ]

        if commands:
            self.client.apply_batch_sync(commands, True)

        self.vehicles.clear()
        self.aggressive_ids.clear()
