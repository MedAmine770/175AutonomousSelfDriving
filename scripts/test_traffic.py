
import carla
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.traffic.spawner import TrafficManager


client = carla.Client("localhost", 2000)
client.set_timeout(120.0)

world = client.get_world()

settings = world.get_settings()
settings.no_rendering_mode = True
settings.synchronous_mode = False
world.apply_settings(settings)

world = client.load_world("Town03", False)

settings = world.get_settings()
settings.synchronous_mode = True
settings.fixed_delta_seconds = 0.05
settings.no_rendering_mode = True
world.apply_settings(settings)

world.set_weather(carla.WeatherParameters.ClearNoon)

traffic = TrafficManager(client, world, seed=42)

try:

    for density in ["D0", "D1", "D2"]:

        for aggression in ["A0", "A1", "A2", "A3"]:

            result = traffic.spawn(density, aggression)

            print(result)

            for _ in range(100):
                world.tick()

            traffic.destroy()

            remaining = len(
                world.get_actors().filter("vehicle.*")
            )

            assert remaining == 0, (
                f"Vehicle leak: {remaining}"
            )

    print("\nALL 12 TRAFFIC CONDITIONS PASSED")

finally:

    traffic.destroy()
    traffic.tm.set_synchronous_mode(False)

    settings = world.get_settings()
    settings.synchronous_mode = False
    settings.fixed_delta_seconds = None
    world.apply_settings(settings)
