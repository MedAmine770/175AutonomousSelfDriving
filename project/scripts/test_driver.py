import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.env.carla_env import CarlaEnv

env = CarlaEnv(curriculum="sanity", seed=100)

completed = 0
collisions = 0
violations = 0

try:

    for episode in range(10):

        obs, info = env.reset()

        done = False
        reward_sum = 0

        while not done:

            _, state = env._observe()

            speed = state["speed"]
            light = state["light"]
            distance = state["light_distance"]
            ttc = state["min_ttc"]

            stopping_distance = speed**2 / 6 + 3

            if ttc < 2.0:
                action = 0

            elif light in ("red", "yellow") and distance <= stopping_distance:
                action = 0

            elif not state["clear"]:
                action = 1

            elif speed < 6:
                action = 4

            elif speed < 9:
                action = 3

            elif speed > 11:
                action = 1

            else:
                action = 2

            obs, reward, terminated, truncated, info = env.step(action)

            reward_sum += reward
            done = terminated or truncated

        completed += int(info["completed"])
        collisions += int(info["collision"])
        violations += int(info["red_violation"])

        print(
            f"Episode {episode+1} | "
            f"Progress: {info['route_progress']:.1%} | "
            f"Completed: {info['completed']} | "
            f"Collision: {info['collision']} | "
            f"Red: {info['red_violation']} | "
            f"Reward: {reward_sum:.2f}",
            flush=True
        )

    print(f"\nCompleted: {completed}/10")
    print(f"Collisions: {collisions}/10")
    print(f"Red violations: {violations}/10")

finally:
    env.close()
