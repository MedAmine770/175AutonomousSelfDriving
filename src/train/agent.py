import torch
import yaml

from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback


class Agent:

    def __init__(
        self,
        env,
        seed=0,
        run_dir="runs/default",
        config_path="configs/base.yaml"
    ):

        with open(
            config_path,
            encoding="utf-8-sig"
        ) as file:

            self.config = yaml.safe_load(file)

        self.env = env
        self.seed = seed
        self.run_dir = Path(run_dir)

        self.run_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        p = self.config["ppo"]

        torch.set_num_threads(p["cpu_threads"])

        self.model = PPO(

            "MlpPolicy",
            env,

            learning_rate=p["learning_rate"],
            n_steps=p["n_steps"],
            batch_size=p["batch_size"],
            n_epochs=p["n_epochs"],

            gamma=p["gamma"],
            gae_lambda=p["gae_lambda"],

            clip_range=p["clip_range"],
            ent_coef=p["ent_coef"],
            vf_coef=p["vf_coef"],
            max_grad_norm=p["max_grad_norm"],

            policy_kwargs={
                "net_arch": {
                    "pi": p["network"],
                    "vf": p["network"]
                },
                "activation_fn": torch.nn.Tanh
            },

            seed=seed,
            device=p["device"],
            verbose=1,

            tensorboard_log=str(
                self.run_dir / "tensorboard"
            )
        )

    def train(self, total_steps=None, callback=None):

        training = self.config["training"]

        if total_steps is None:
            total_steps = training["total_steps"]

        checkpoint = CheckpointCallback(

            save_freq=training["checkpoint_frequency"],

            save_path=str(
                self.run_dir / "checkpoints"
            ),

            name_prefix="ppo"
        )

        callbacks = [checkpoint]

        if callback is not None:
            callbacks.append(callback)

        self.model.learn(

            total_timesteps=total_steps,

            callback=callbacks,

            progress_bar=False
        )

        self.save(self.run_dir / "final_model")

    def predict(self, observation, deterministic=True):

        action, _ = self.model.predict(
            observation,
            deterministic=deterministic
        )

        return int(action.item())

    def save(self, path):

        self.model.save(str(path))

    def load(self, path):

        self.model = PPO.load(
            str(path),
            env=self.env,
            device=self.config["ppo"]["device"]
        )
