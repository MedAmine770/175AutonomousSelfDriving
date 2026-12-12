import sys
import time
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from stable_baselines3.common.env_checker import check_env
from src.env.carla_env import CarlaEnv


env = CarlaEnv(
    curriculum="sanity",
    seed=42
)

try:

    print("Checking Gymnasium compatibility...")

    check_env(env, warn=True)

    print("GYMNASIUM CHECK PASSED")

    start = time.perf_counter()

    total_steps = 0

    for episode in range(30):

        obs, info = env.reset()

        terminated = False
        truncated = False

        episode_reward = 0.0
        steps = 0

        while not (terminated or truncated):

            action = env.action_space.sample()

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            assert env.observation_space.contains(obs)

            episode_reward += reward
            steps += 1
            total_steps += 1

        print(
            f"Episode {episode + 1} | "
            f"Map: {info['map']} | "
            f"Steps: {steps} | "
            f"Reward: {episode_reward:.2f} | "
            f"Collision: {info['collision']} | "
            f"Red: {info['red_violation']} | "
            f"Completed: {info['completed']}"
        )

        env._cleanup()

        remaining = len(
            env.world.get_actors().filter("vehicle.*")
        )

        assert remaining == 0, (
            f"Vehicle leak: {remaining}"
        )

    elapsed = time.perf_counter() - start

    print(
        f"\nEffective steps/sec: "
        f"{total_steps / elapsed:.2f}"
    )

    print("ENVIRONMENT SMOKE TEST PASSED")

finally:

    env.close()
