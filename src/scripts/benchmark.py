

import carla
import time
import random

HOST = "localhost"
PORT = 2000
TICKS = 400
DELTA = 0.05
MAPS = ["Town03", "Town10HD", "Town05"]

random.seed(42)

client = carla.Client(HOST, PORT)
client.set_timeout(120.0)

print("=" * 60)
print("MORE CARS OR WORSE DRIVERS")
print("M0 - Simulation Speed Benchmark")
print("=" * 60)

print("Client:", client.get_client_version())
print("Server:", client.get_server_version())

if client.get_client_version() != client.get_server_version():
    raise RuntimeError("CARLA version mismatch")

results = []


def benchmark(world, count):

    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(42)

    vehicles = []

    try:
        blueprints = [
            bp for bp in world.get_blueprint_library().filter("vehicle.*")
            if bp.has_attribute("number_of_wheels")
            and int(bp.get_attribute("number_of_wheels")) == 4
        ]

        points = world.get_map().get_spawn_points()
        random.shuffle(points)

        for point in points:

            if len(vehicles) >= count:
                break

            vehicle = world.try_spawn_actor(
                random.choice(blueprints), point
            )

            if vehicle is not None:
                vehicles.append(vehicle)
                vehicle.set_autopilot(True, 8000)

        print(f"Vehicles spawned: {len(vehicles)}/{count}")

        # Warm up
        for _ in range(40):
            world.tick()

        start = time.perf_counter()

        for _ in range(TICKS):
            world.tick()

        elapsed = time.perf_counter() - start

        speed = TICKS / elapsed / 2

        print(f"Agent steps/sec: {speed:.2f}")

        return speed, len(vehicles)

    finally:
        for vehicle in vehicles:
            if vehicle.is_alive:
                vehicle.destroy()

        world.tick()
        tm.set_synchronous_mode(False)


try:

    for map_name in MAPS:

        print(f"\nLoading {map_name}...")

        # Disable rendering BEFORE changing maps
        world = client.get_world()
        settings = world.get_settings()
        settings.no_rendering_mode = True
        settings.synchronous_mode = False
        world.apply_settings(settings)

        # False preserves the simulator settings
        world = client.load_world(map_name, False)

        settings = world.get_settings()
        settings.no_rendering_mode = True
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = DELTA
        world.apply_settings(settings)

        world.set_weather(carla.WeatherParameters.ClearNoon)

        print("Map loaded:", world.get_map().name)
        print("Spawn points:", len(world.get_map().get_spawn_points()))

        for count in [10, 30, 60]:

            print(f"\nTesting {count} NPC vehicles...")

            speed, actual_count = benchmark(world, count)

            results.append(
                (map_name, actual_count, speed)
            )

    print("\n" + "=" * 60)
    print("FINAL BENCHMARK RESULTS")
    print("=" * 60)

    for name, count, speed in results:
        print(
            f"{name:12} | "
            f"{count:3} vehicles | "
            f"{speed:.2f} steps/sec"
        )

    training_speeds = [
        speed for name, count, speed in results
        if name in ("Town03", "Town10HD")
    ]

    # Conservative estimate using slowest training result
    estimated_speed = min(training_speeds)

    print(f"\nConservative simulator speed: {estimated_speed:.2f}")

    for budget in [50000, 100000, 200000]:

        hours = budget / estimated_speed / 3600

        print(f"\nBudget: {budget:,} steps per run")
        print(f"1 run:   {hours:.2f} hours")
        print(f"6 runs:  {hours * 6:.2f} hours")
        print(f"12 runs: {hours * 12:.2f} hours")

    print("\nBenchmark complete!")

finally:

    world = client.get_world()
    settings = world.get_settings()
    settings.synchronous_mode = False
    settings.fixed_delta_seconds = None
    settings.no_rendering_mode = True
    world.apply_settings(settings)

