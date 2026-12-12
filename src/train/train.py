import argparse
import csv
import json
import os
import time
import shutil
import random
import subprocess

from pathlib import Path

import numpy as np
import torch
import yaml

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from src.env.carla_env import CarlaEnv
from src.train.agent import Agent
from src.train.curriculum import Curriculum


class TrainingLogger(BaseCallback):

    FIELDS = [
        "total_steps", "map", "density", "aggression",
        "stage", "reward", "length", "collision",
        "red_violation", "completed", "stuck",
        "timeout", "near_misses", "distance",
        "route_progress", "average_speed", "average_jerk"
    ]

    def __init__(self, run_dir, total_steps):

        super().__init__()

        self.run_dir = Path(run_dir)
        self.total_steps = total_steps
        self.started = time.perf_counter()
        self.initial_steps = 0

        path = self.run_dir / "episodes.csv"
        exists = path.exists()

        self.file = open(
            path, "a", newline="", encoding="utf-8"
        )

        self.writer = csv.DictWriter(
            self.file, fieldnames=self.FIELDS
        )

        if not exists:
            self.writer.writeheader()

    def _on_training_start(self):

        self.initial_steps = self.model.num_timesteps

    def _on_step(self):

        for info, done in zip(
            self.locals.get("infos", []),
            self.locals.get("dones", [])
        ):

            if not done:
                continue

            row = {
                key: info.get(key, "")
                for key in self.FIELDS
            }

            episode = info.get("episode", {})

            row.update({
                "total_steps": self.num_timesteps,
                "reward": episode.get("r", 0),
                "length": episode.get("l", 0)
            })

            self.writer.writerow(row)
            self.file.flush()

            for key in [
                "collision", "red_violation",
                "completed", "near_misses",
                "route_progress", "average_speed",
                "average_jerk", "stuck"
            ]:

                self.logger.record_mean(
                    f"driving/{key}",
                    float(info.get(key, 0))
                )

            elapsed = time.perf_counter() - self.started

            fps = (
                self.num_timesteps - self.initial_steps
            ) / max(elapsed, 0.001)

            print(
                f"{self.num_timesteps}/{self.total_steps} | "
                f"{row['map']} | "
                f"{row['density']}{row['aggression']} | "
                f"Reward: {row['reward']:.2f} | "
                f"Progress: {info.get('route_progress',0):.1%} | "
                f"Collision: {row['collision']} | "
                f"Red: {row['red_violation']} | "
                f"Completed: {row['completed']} | "
                f"FPS: {fps:.1f}",
                flush=True
            )

        return True

    def close(self):

        if not self.file.closed:
            self.file.close()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--curriculum",
        choices=list(Curriculum.SETUPS),
        required=True
    )

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=98304)
    parser.add_argument("--block", type=int, default=8192)
    parser.add_argument("--index", type=int, default=0)

    args = parser.parse_args()

    with open(
        "configs/base.yaml",
        encoding="utf-8-sig"
    ) as f:
        config = yaml.safe_load(f)

    rollout = config["ppo"]["n_steps"]

    if (
        args.steps <= 0
        or args.block <= 0
        or args.steps % args.block
        or args.block % rollout
        or not 0 <= args.index < args.steps // args.block
    ):
        raise ValueError("Invalid training block configuration")

    offset = args.index * args.block

    map_name = (
        "Town03" if args.index % 2 == 0
        else "Town10HD"
    )

    os.environ["CARLA_TRAIN_MAP"] = map_name

    run_dir = (
        Path("runs")
        / args.curriculum
        / f"seed_{args.seed}"
    )

    run_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = run_dir / "latest.zip"

    if args.index == 0 and (
        checkpoint.exists()
        or (run_dir / "episodes.csv").exists()
    ):
        raise RuntimeError("Run already exists")

    if args.index > 0 and not checkpoint.exists():
        raise RuntimeError("Previous checkpoint missing")

    if args.index == 0:

        shutil.copy(
            "configs/base.yaml",
            run_dir / "config.yaml"
        )

        try:
            git_hash = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True
            ).strip()
        except Exception:
            git_hash = "unavailable"

        metadata = {
            "curriculum": args.curriculum,
            "seed": args.seed,
            "total_steps": args.steps,
            "block_steps": args.block,
            "git_hash": git_hash,
            "maps": ["Town03", "Town10HD"],
            "stages": Curriculum.SETUPS[args.curriculum]
        }

        with open(
            run_dir / "metadata.json",
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(metadata, f, indent=4)

    else:

        with open(
            run_dir / "metadata.json",
            encoding="utf-8"
        ) as f:
            metadata = json.load(f)

        if (
            metadata["total_steps"] != args.steps
            or metadata["block_steps"] != args.block
        ):
            raise RuntimeError("Training configuration changed")

    block_seed = args.seed * 10000 + args.index

    random.seed(block_seed)
    np.random.seed(block_seed)
    torch.manual_seed(block_seed)

    torch.set_num_threads(
        config["ppo"]["cpu_threads"]
    )

    raw_env = CarlaEnv(
        curriculum=args.curriculum,
        seed=block_seed,
        total_steps=args.steps
    )

    raw_env.total_steps = offset

    env = Monitor(raw_env)

    callback = TrainingLogger(
        run_dir, args.steps
    )

    try:

        if args.index == 0:

            agent = Agent(
                env=env,
                seed=args.seed,
                run_dir=str(run_dir)
            )

            model = agent.model

        else:

            model = PPO.load(
                str(checkpoint),
                env=env,
                device="cpu"
            )

            if model.num_timesteps != offset:
                raise RuntimeError(
                    "Checkpoint step counter mismatch"
                )

        print(
            f"\nBLOCK {args.index + 1} | "
            f"{map_name} | "
            f"Steps {offset} to {offset + args.block}",
            flush=True
        )

        model.learn(
            total_timesteps=args.block,
            reset_num_timesteps=False,
            callback=callback,
            tb_log_name="PPO"
        )

        model.save(str(run_dir / "latest"))

        model.save(
            str(run_dir / f"checkpoint_{model.num_timesteps}")
        )

        if model.num_timesteps == args.steps:
            model.save(str(run_dir / "final_model"))

        print(
            f"BLOCK COMPLETE: {model.num_timesteps} steps",
            flush=True
        )

    finally:

        callback.close()
        env.close()


if __name__ == "__main__":
    main()
