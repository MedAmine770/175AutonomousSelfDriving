import os
import gc
import carla
import gymnasium as gym
import numpy as np
import math
import yaml
import random

from gymnasium import spaces

from src.traffic.spawner import TrafficManager
from src.env.route import RoutePlanner
from src.env.lateral import LateralController
from src.metrics.ttc import SafetyMetrics
from src.train.curriculum import Curriculum


class CarlaEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(
        self,
        curriculum="sanity",
        seed=0,
        total_steps=100000,
        config_path="configs/base.yaml"
    ):

        super().__init__()

        with open(config_path, encoding="utf-8-sig") as f:
            self.config = yaml.safe_load(f)

        self.sim = self.config["simulation"]
        self.cfg = self.config["environment"]
        self.rw = self.config["reward"]

        self.seed_value = seed
        self.rng = random.Random(seed)

        self.curriculum = Curriculum(
            curriculum, total_steps
        )

        self.client = carla.Client(
            self.sim["host"],
            self.sim["port"]
        )

        self.client.set_timeout(
            self.sim["timeout"]
        )

        self.maps = [os.environ.get("CARLA_TRAIN_MAP", "Town03")]

        self.dt = self.sim["fixed_delta_seconds"]
        self.repeat = self.sim["action_repeat"]

        self.step_dt = self.dt * self.repeat

        self.action_space = spaces.Discrete(5)
        self.action_space.seed(seed)

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(58,),
            dtype=np.float32
        )

        self.total_steps = 0
        self.episode_number = 0

        self.world = self.client.get_world()

        self.ego = None
        self.sensor = None
        self.traffic = None
        self.route = None

        self.lateral = LateralController(
            dt=self.dt
        )

        self.collision = False
        self.collision_impulse = 0.0
        self.collision_actor = None

        self.light_stops = []

    def _load_world(self, map_name):

        current_map = self.world.get_map().name.split("/")[-1]

        if current_map != map_name:

            self.light_stops.clear()
            self.route = None
            self.traffic = None

            settings = self.world.get_settings()
            settings.no_rendering_mode = False
            settings.synchronous_mode = False

            self.world.apply_settings(settings)

            self.world = None
            gc.collect()

            self.world = self.client.load_world(
                map_name, False
            )

        settings = self.world.get_settings()

        settings.synchronous_mode = True
        settings.no_rendering_mode = False
        settings.fixed_delta_seconds = self.dt

        self.world.apply_settings(settings)

        self.world.set_weather(
            carla.WeatherParameters.ClearNoon
        )

    def _on_collision(self, event):

        self.collision = True

        impulse = event.normal_impulse

        magnitude = math.sqrt(
            impulse.x ** 2
            + impulse.y ** 2
            + impulse.z ** 2
        )

        self.collision_impulse = max(
            self.collision_impulse,
            magnitude
        )

        self.collision_actor = event.other_actor.id

    def _cleanup(self):

        if self.sensor is not None:

            self.sensor.stop()
            self.sensor.destroy()
            self.sensor = None

        if self.ego is not None:

            if self.ego.is_alive:
                self.ego.destroy()

            self.ego = None

        if self.traffic is not None:

            self.traffic.destroy()
            self.traffic.tm.set_synchronous_mode(False)
            self.traffic = None

    def _cache_lights(self):

        self.light_stops = []

        lights = self.world.get_actors().filter(
            "traffic.traffic_light*"
        )

        for light in lights:

            for wp in light.get_stop_waypoints():

                for i, (route_wp, _) in enumerate(
                    self.route.route
                ):

                    if route_wp.road_id != wp.road_id:
                        continue

                    if route_wp.lane_id != wp.lane_id:
                        continue

                    distance = (
                        route_wp.transform.location.distance(
                            wp.transform.location
                        )
                    )

                    if distance <= 2.5:

                        self.light_stops.append(
                            (light, wp, i)
                        )

                        break

    def _front_position(self):

        transform = self.ego.get_transform()
        forward = transform.get_forward_vector()

        center = transform.transform(
            self.ego.bounding_box.location
        )

        extent = self.ego.bounding_box.extent.x

        return carla.Location(
            x=center.x + forward.x * extent,
            y=center.y + forward.y * extent,
            z=center.z
        )

    def _signed_stop_distance(self, waypoint):

        front = self._front_position()

        stop = waypoint.transform.location
        forward = waypoint.transform.get_forward_vector()

        return (
            (stop.x - front.x) * forward.x
            + (stop.y - front.y) * forward.y
        )

    def _traffic_light(self):

        candidates = []

        for light, wp, index in self.light_stops:

            if index < self.route.index - 2:
                continue

            distance = self._signed_stop_distance(wp)

            route_distance = (
                self.route.distances[index]
                - self.route.distances[self.route.index]
            )

            if (
                -2.0 <= distance <= 60.0
                and -4.0 <= route_distance <= 60.0
            ):

                candidates.append(
                    (route_distance, light, wp, distance)
                )

        if not candidates:

            return "none", 60.0

        _, light, _, distance = min(
            candidates, key=lambda item: item[0]
        )

        state = light.get_state()

        names = {
            carla.TrafficLightState.Red: "red",
            carla.TrafficLightState.Yellow: "yellow",
            carla.TrafficLightState.Green: "green"
        }

        return names.get(state, "none"), max(
            0.0, distance
        )

    def _light_snapshot(self):

        result = []

        for light, wp, index in self.light_stops:

            if abs(index - self.route.index) > 15:
                continue

            distance = self._signed_stop_distance(wp)

            result.append(
                (light, wp, distance)
            )

        return result

    def _check_red_crossing(self, previous):

        location = self._front_position()

        for light, wp, old_distance in previous:

            new_distance = self._signed_stop_distance(wp)

            if not (
                old_distance > 0
                and new_distance <= 0
            ):
                continue

            stop = wp.transform.location
            right = wp.transform.get_right_vector()

            lateral = abs(
                (location.x - stop.x) * right.x
                + (location.y - stop.y) * right.y
            )

            if lateral > wp.lane_width / 2:
                continue

            if light.get_state() == carla.TrafficLightState.Red:
                return True

        return False

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        if seed is not None:
            self.seed_value = seed
            self.rng.seed(seed)
            self.action_space.seed(seed)

        self._cleanup()

        map_name = self.maps[
            (self.episode_number // 10) % len(self.maps)
        ]

        episode_seed = self.rng.randrange(
            0, 2**31 - 1
        )

        self._load_world(map_name)

        self.route = RoutePlanner(
            self.world,
            seed=episode_seed
        )

        self.traffic = TrafficManager(
            self.client,
            self.world,
            port=self.sim["traffic_manager_port"],
            seed=episode_seed
        )

        try:

            start, _ = self.route.generate(
                self.cfg["route_min_m"],
                self.cfg["route_max_m"]
            )

            bp = self.world.get_blueprint_library().find(
                "vehicle.tesla.model3"
            )

            bp.set_attribute("role_name", "ego")

            self.ego = self.world.try_spawn_actor(
                bp, start
            )

            if self.ego is None:
                raise RuntimeError("Ego spawn failed")

            self.ego.set_autopilot(False)

            self.ego.apply_control(
                carla.VehicleControl(brake=1.0)
            )

            density, aggression = (
                self.curriculum.get_conditions(
                    self.total_steps
                )
            )

            self.traffic_info = self.traffic.spawn(
                density, aggression
            )

            for _ in range(10):
                self.world.tick()

            sensor_bp = (
                self.world.get_blueprint_library().find(
                    "sensor.other.collision"
                )
            )

            self.sensor = self.world.spawn_actor(
                sensor_bp,
                carla.Transform(),
                attach_to=self.ego
            )

            self.collision = False
            self.collision_impulse = 0.0
            self.collision_actor = None
            self.red_violation = False

            self.sensor.listen(self._on_collision)

            self.lateral.reset()

            self._cache_lights()

            if not self.light_stops:
                raise RuntimeError(
                    "Route has no matched traffic stop line"
                )

            self.episode_steps = 0
            self.episode_number += 1

            self.stuck_time = 0.0
            self.previous_control = -1.0
            self.previous_acceleration = 0.0

            self.distance_travelled = 0.0
            self.speed_sum = 0.0
            self.jerk_sum = 0.0

            self.near_misses = 0
            self.last_near_miss = {}

            self.map_name = map_name

            obs, state = self._observe()

            return obs, self._info(state)

        except Exception:

            self._cleanup()
            raise

    def _observe(self):

        snapshot = self.world.get_snapshot()

        ego_state = snapshot.find(self.ego.id)

        transform = ego_state.get_transform()
        position = transform.location

        velocity = ego_state.get_velocity()
        acceleration = ego_state.get_acceleration()

        yaw = math.radians(
            transform.rotation.yaw
        )

        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)

        speed = math.sqrt(
            velocity.x ** 2 + velocity.y ** 2
        )

        accel = (
            acceleration.x * cos_yaw
            + acceleration.y * sin_yaw
        )

        speed_limit = self.ego.get_speed_limit()

        light, light_distance = self._traffic_light()

        junction_distance = self.route.junction_distance()

        obs = [

            speed / 30.0,
            accel / 10.0,
            speed_limit / 120.0,
            self.route.progress(),

            float(light == "red"),
            float(light == "yellow"),
            float(light == "green"),
            float(light == "none"),

            light_distance / 60.0,
            junction_distance / 60.0
        ]

        nearby = []
        min_ttc = 10.0
        clear = True
        risky_ids = []

        for vehicle in self.traffic.vehicles:

            actor = snapshot.find(vehicle.id)

            if actor is None:
                continue

            other = actor.get_transform()
            other_velocity = actor.get_velocity()

            dx = other.location.x - position.x
            dy = other.location.y - position.y

            distance = math.hypot(dx, dy)

            if distance > 50.0:
                continue

            x = dx * cos_yaw + dy * sin_yaw
            y = -dx * sin_yaw + dy * cos_yaw

            dvx = other_velocity.x - velocity.x
            dvy = other_velocity.y - velocity.y

            vx = dvx * cos_yaw + dvy * sin_yaw
            vy = -dvx * sin_yaw + dvy * cos_yaw

            heading = math.radians(
                other.rotation.yaw
                - transform.rotation.yaw
            )

            heading = math.atan2(
                math.sin(heading),
                math.cos(heading)
            )

            in_path = (
                0.0 < x < 50.0
                and abs(y) < 2.2
            )

            ttc = SafetyMetrics.time_to_collision(
                [x, y], [vx, vy]
            )

            min_ttc = min(min_ttc, ttc)

            if ttc < 1.5:
                risky_ids.append(vehicle.id)

            if (
                in_path and x < 12.0
            ) or ttc < 3.0:

                clear = False

            features = [

                x / 50.0,
                y / 50.0,

                vx / 30.0,
                vy / 30.0,

                heading / math.pi,

                float(in_path),
                ttc / 10.0,
                1.0
            ]

            nearby.append(
                (distance, vehicle.id, features)
            )

        nearby.sort(
            key=lambda item: (item[0], item[1])
        )

        for _, _, features in nearby[:6]:

            obs.extend(features)

        missing = 6 - min(len(nearby), 6)

        for _ in range(missing):

            obs.extend(
                [0.0, 0.0, 0.0, 0.0,
                 0.0, 0.0, 1.0, 0.0]
            )

        obs = np.clip(
            np.asarray(obs, dtype=np.float32),
            -1.0, 1.0
        )

        state = {

            "speed": speed,
            "acceleration": accel,
            "speed_limit": speed_limit,

            "light": light,
            "light_distance": light_distance,

            "min_ttc": min_ttc,
            "clear": clear,
            "risky_ids": risky_ids
        }

        return obs, state

    def _reward(
        self,
        state,
        progress,
        control,
        completed
    ):

        reward = self.rw["progress"] * progress

        if completed:
            reward += self.rw["completion"]

        if self.collision:
            reward += self.rw["collision"]

        if self.red_violation:
            reward += self.rw["red_light"]

        if state["min_ttc"] < self.rw["near_miss_ttc"]:
            reward += self.rw["near_miss"]

        excess_speed = max(
            0.0,
            state["speed"] * 3.6
            - state["speed_limit"]
        )

        reward += self.rw["overspeed"] * excess_speed

        if (
            state["speed"] < self.cfg["stuck_speed_ms"]
            and state["light"] in ("green", "none")
            and state["clear"]
        ):

            reward += self.rw["idle"]

        reward += (
            self.rw["harsh_control"]
            * abs(control - self.previous_control)
        )

        return float(reward)

    def step(self, action):

        action = int(action)

        if not self.action_space.contains(action):
            raise ValueError("Invalid action")

        command = self.config["actions"][action]

        throttle = command["throttle"]
        brake = command["brake"]

        control = throttle - brake

        progress = 0.0
        ticks = 0

        for _ in range(self.repeat):

            previous_lights = self._light_snapshot()

            transform = self.ego.get_transform()

            target = self.route.target()

            steer = self.lateral.run_step(
                transform, target
            )

            self.ego.apply_control(
                carla.VehicleControl(
                    throttle=throttle,
                    brake=brake,
                    steer=steer
                )
            )

            camera = self.ego.get_transform()
            forward = camera.get_forward_vector()

            location = camera.location - forward * 7.0
            location.z += 4.0

            self.world.get_spectator().set_transform(
                carla.Transform(
                    location,
                    carla.Rotation(
                        pitch=-20.0,
                        yaw=camera.rotation.yaw
                    )
                )
            )

            self.world.tick()
            ticks += 1

            progress += self.route.update(
                self.ego.get_location()
            )

            if self._check_red_crossing(previous_lights):
                self.red_violation = True

            if self.collision or self.red_violation:
                break

        self.total_steps += 1
        self.episode_steps += 1

        elapsed = self.episode_steps * self.step_dt

        self.distance_travelled += progress

        obs, state = self._observe()

        self.speed_sum += state["speed"]

        jerk = abs(
            state["acceleration"]
            - self.previous_acceleration
        ) / (ticks * self.dt)

        self.jerk_sum += jerk

        self.previous_acceleration = state["acceleration"]

        for actor_id in state["risky_ids"]:

            previous = self.last_near_miss.get(
                actor_id, -100.0
            )

            if elapsed - previous >= 2.0:

                self.near_misses += 1
                self.last_near_miss[actor_id] = elapsed

        if (
            state["speed"] < self.cfg["stuck_speed_ms"]
            and state["light"] in ("green", "none")
            and state["clear"]
        ):

            self.stuck_time += ticks * self.dt

        else:

            self.stuck_time = 0.0

        stuck = (
            self.stuck_time >= self.cfg["stuck_seconds"]
        )

        completed = self.route.completed(
            self.ego.get_location()
        )

        completed = (
            completed
            and not self.collision
            and not self.red_violation
        )

        terminated = bool(
            completed
            or self.collision
            or self.red_violation
            or stuck
        )

        truncated = bool(
            elapsed >= self.cfg["max_episode_seconds"]
            and not terminated
        )

        reward = self._reward(
            state,
            progress,
            control,
            completed
        )

        self.previous_control = control

        info = self._info(state)

        info.update({

            "completed": completed,
            "stuck": stuck,
            "timeout": truncated,

            "average_speed": (
                self.speed_sum / self.episode_steps
            ),

            "average_jerk": (
                self.jerk_sum / self.episode_steps
            )
        })

        return obs, reward, terminated, truncated, info

    def _info(self, state):

        return {

            "map": self.map_name,

            "density": self.traffic_info["density"],
            "aggression": self.traffic_info["aggression"],

            "stage": self.curriculum.get_stage(
                self.total_steps
            ),

            "collision": self.collision,
            "collision_actor": self.collision_actor,
            "collision_impulse": self.collision_impulse,

            "red_violation": self.red_violation,
            "near_misses": self.near_misses,

            "min_ttc": state["min_ttc"],
            "light": state["light"],

            "speed": state["speed"],

            "distance": self.distance_travelled,
            "route_progress": self.route.progress()
        }

    def close(self):

        self._cleanup()

        settings = self.world.get_settings()

        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        settings.no_rendering_mode = False

        self.world.apply_settings(settings)

