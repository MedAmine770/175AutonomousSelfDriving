import argparse
import csv
import os
import time
from pathlib import Path

import torch
import numpy as np

from stable_baselines3 import PPO

from src.env.carla_env import CarlaEnv
from src.eval.scenarios import FixedConditions, SCENARIOS
from src.metrics.fault import FaultClassifier


CURRICULA = [
    "fixed_hard",
    "density_then_aggression",
    "aggression_then_density",
    "density_only"
]

FIELDS = [
    "agent", "seed", "scenario", "episode",
    "episode_seed", "map", "density", "aggression",
    "completed", "collision", "fault",
    "collision_impulse", "red_violation",
    "near_misses", "minimum_ttc",
    "stuck", "timeout", "route_progress",
    "route_length", "distance",
    "average_speed", "average_jerk",
    "reward", "steps", "duration"
]


class RuleBasedAgent:

    def predict(self, obs, deterministic=True):

        speed = obs[0] * 30.0
        red = obs[4] > 0.5
        yellow = obs[5] > 0.5
        distance = obs[8] * 60.0

        ttc = 10.0
        blocked = False

        for i in range(6):

            vehicle = obs[10 + i * 8:18 + i * 8]

            if vehicle[7] < 0.5:
                continue

            ttc = min(ttc, vehicle[6] * 10.0)

            if vehicle[5] > 0.5 and vehicle[0] * 50.0 < 12.0:
                blocked = True

        stopping_distance = speed ** 2 / 6.0 + 3.0

        if ttc < 2.0:
            action = 0

        elif (red or yellow) and distance <= stopping_distance:
            action = 0

        elif blocked or ttc < 3.0:
            action = 1

        elif speed < 6.0:
            action = 4

        elif speed < 9.0:
            action = 3

        elif speed > 11.0:
            action = 1

        else:
            action = 2

        return np.array(action), None


class EvaluationEnv(CarlaEnv):

    def _load_world(self, map_name):
        super()._load_world(map_name)
        self.world.reset_all_traffic_lights()


class Evaluator:

    def __init__(self, agent_name, seed, scenario, episodes, output):

        if scenario == "T2":
            raise ValueError("T2 scripted runner is not implemented yet")

        os.environ["CARLA_TRAIN_MAP"] = "Town05"

        self.agent_name = agent_name
        self.seed = seed
        self.scenario = scenario
        self.episodes = episodes

        torch.set_num_threads(2)

        if agent_name == "rule_based":

            self.model = RuleBasedAgent()

        else:

            path = Path("runs") / agent_name / f"seed_{seed}" / "final_model.zip"

            self.model = PPO.load(str(path), device="cpu")

            assert self.model.num_timesteps == 98304

        self.env = EvaluationEnv(curriculum="sanity", seed=10000)

        self.env.curriculum = FixedConditions(scenario)

        self.output = Path(output)
        self.output.parent.mkdir(parents=True, exist_ok=True)

    def completed_episodes(self):

        if not self.output.exists():
            return set()

        with self.output.open(newline="", encoding="utf-8") as f:

            return {
                int(row["episode"])
                for row in csv.DictReader(f)
                if row["agent"] == self.agent_name
                and int(row["seed"]) == self.seed
                and row["scenario"] == self.scenario
            }

    def evaluate(self):

        finished = self.completed_episodes()

        try:

            new_file = not self.output.exists()

            with self.output.open("a", newline="", encoding="utf-8") as f:

                writer = csv.DictWriter(f, fieldnames=FIELDS)

                if new_file:
                    writer.writeheader()

                for episode in range(self.episodes):

                    if episode in finished:
                        continue

                    episode_seed = 10000 + episode

                    started = time.perf_counter()

                    obs, info = self.env.reset(seed=episode_seed)

                    done = False
                    reward_sum = 0.0
                    steps = 0
                    minimum_ttc = 10.0
                    fault = "none"

                    while not done:

                        before = FaultClassifier.snapshot(self.env)

                        action, _ = self.model.predict(
                            obs, deterministic=True
                        )

                        obs, reward, terminated, truncated, info = self.env.step(
                            int(action.item())
                        )

                        steps += 1
                        reward_sum += reward

                        minimum_ttc = min(
                            minimum_ttc,
                            info["min_ttc"]
                        )

                        done = terminated or truncated

                        if info["collision"]:

                            fault = FaultClassifier.classify(
                                before,
                                self.env.ego.id,
                                info["collision_actor"],
                                info["red_violation"]
                            )

                    row = {
                        key: info.get(key, "")
                        for key in FIELDS
                    }

                    row.update({
                        "agent": self.agent_name,
                        "seed": self.seed,
                        "scenario": self.scenario,
                        "episode": episode,
                        "episode_seed": episode_seed,
                        "fault": fault,
                        "minimum_ttc": minimum_ttc,
                        "route_length": self.env.route.length,
                        "reward": reward_sum,
                        "steps": steps,
                        "duration": time.perf_counter() - started
                    })

                    writer.writerow(row)
                    f.flush()

                    print(
                        f"{self.agent_name} | Seed {self.seed} | "
                        f"{self.scenario} | {episode+1}/{self.episodes} | "
                        f"Progress: {info['route_progress']:.1%} | "
                        f"Completed: {info['completed']} | "
                        f"Collision: {info['collision']} | "
                        f"Red: {info['red_violation']} | "
                        f"Time: {row['duration']:.1f}s",
                        flush=True
                    )

        finally:
            self.env.close()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--agent",
        choices=CURRICULA + ["rule_based"],
        required=True
    )

    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument(
        "--scenario",
        choices=list(SCENARIOS),
        required=True
    )

    parser.add_argument("--episodes", type=int, default=50)

    parser.add_argument(
        "--output",
        default="runs/evaluation/results.csv"
    )

    args = parser.parse_args()

    evaluator = Evaluator(
        args.agent,
        args.seed,
        args.scenario,
        args.episodes,
        args.output
    )

    evaluator.evaluate()


if __name__ == "__main__":
    main()
