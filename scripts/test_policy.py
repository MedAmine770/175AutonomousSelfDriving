import sys
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.env.carla_env import CarlaEnv

env = CarlaEnv(curriculum="sanity", seed=500)

model = PPO.load(
    "runs/sanity/seed_0/final_model.zip",
    device="cpu"
)

results = []

try:

    for episode in range(25):

        obs, info = env.reset()
        done = False

        while not done:

            action, _ = model.predict(
                obs, deterministic=True
            )

            obs, reward, terminated, truncated, info = env.step(
                int(action.item())
            )

            done = terminated or truncated

        results.append(info.copy())

        print(
            f"Episode {episode+1} | "
            f"Progress: {info['route_progress']:.1%} | "
            f"Completed: {info['completed']} | "
            f"Collision: {info['collision']} | "
            f"Red: {info['red_violation']}",
            flush=True
        )

    print("\nEVALUATION SUMMARY")

    for key in ["completed", "collision", "red_violation", "stuck"]:
        print(f"{key}: {sum(r[key] for r in results)}/25")

    print(
        "Mean route progress:",
        f"{np.mean([r['route_progress'] for r in results]):.1%}"
    )

    print(
        "Mean speed:",
        f"{np.mean([r['average_speed'] for r in results])*3.6:.2f} km/h"
    )

finally:
    env.close()
