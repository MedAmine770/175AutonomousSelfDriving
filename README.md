# More Cars or Worse Drivers? — CS 175 Project 9

Mohamed Amine Oulahyane and Santhosh Uppu.

## Run the demonstration

From the extracted `project/` directory, install dependencies once: `python -m pip install -r requirements.txt`. Then run `jupyter notebook project.ipynb` and select Run All, or use `jupyter nbconvert --to notebook --execute --inplace project.ipynb`. Open `project.html` to view saved outputs without installing anything. The executed notebook took 8.93 seconds including kernel startup and export on the packaging environment; dependency installation is excluded. No CARLA server is required.

The offline actor uses original saved weights and illustrative inputs, not live simulation. The original simulator scripts require CARLA 0.9.16, its PythonAPI navigation agents, and compatible dependencies listed in requirements-original.txt. Run original scripts from project/ with the project root and CARLA PythonAPI/carla on PYTHONPATH. Original scripts/tests are retained at their original paths and copied into src/ for submission.

Video: https://drive.google.com/file/d/1Iy6wht4goiQFqJAH6hsOf-sjAmWKh_uW/view?usp=drive_web (traffic visualization). GitHub: https://github.com/MedAmine770/175AutonomousSelfDriving (access unverified).

## File inventory

- `.gitignore` — Git exclusion rules.
- `README.md` — Setup instructions and one-line inventory of every submitted file.
- `configs/base.yaml` — Base simulation, observation, reward and PPO settings.
- `configs/curricula.yaml` — Original empty placeholder module.
- `configs/eval.yaml` — Original empty placeholder module.
- `configs/traffic_levels.yaml` — Original empty placeholder module.
- `project.html` — HTML export of the executed notebook with all outputs.
- `project.ipynb` — Executed offline demonstration of original PPO predictions and evaluation results.
- `requirements-original.txt` — Original simulator dependency snapshot, with local CARLA wheel path replaced by version.
- `requirements.txt` — Portable dependencies for the offline notebook.
- `runs/aggression_then_density/seed_0/config.yaml` — Configuration snapshot for this training run.
- `runs/aggression_then_density/seed_0/episodes.csv` — Recorded training episode metrics.
- `runs/aggression_then_density/seed_0/final_model.zip` — Original saved PPO model and optimizer checkpoint.
- `runs/aggression_then_density/seed_0/metadata.json` — Training run metadata.
- `runs/aggression_then_density/seed_1/config.yaml` — Configuration snapshot for this training run.
- `runs/aggression_then_density/seed_1/episodes.csv` — Recorded training episode metrics.
- `runs/aggression_then_density/seed_1/final_model.zip` — Original saved PPO model and optimizer checkpoint.
- `runs/aggression_then_density/seed_1/metadata.json` — Training run metadata.
- `runs/aggression_then_density/seed_2/config.yaml` — Configuration snapshot for this training run.
- `runs/aggression_then_density/seed_2/episodes.csv` — Recorded training episode metrics.
- `runs/aggression_then_density/seed_2/final_model.zip` — Original saved PPO model and optimizer checkpoint.
- `runs/aggression_then_density/seed_2/metadata.json` — Training run metadata.
- `runs/demo/results.csv` — Separate demo results, excluded from official evaluation.
- `runs/density_only/seed_0/config.yaml` — Configuration snapshot for this training run.
- `runs/density_only/seed_0/episodes.csv` — Recorded training episode metrics.
- `runs/density_only/seed_0/final_model.zip` — Original saved PPO model and optimizer checkpoint.
- `runs/density_only/seed_0/metadata.json` — Training run metadata.
- `runs/density_only/seed_1/config.yaml` — Configuration snapshot for this training run.
- `runs/density_only/seed_1/episodes.csv` — Recorded training episode metrics.
- `runs/density_only/seed_1/final_model.zip` — Original saved PPO model and optimizer checkpoint.
- `runs/density_only/seed_1/metadata.json` — Training run metadata.
- `runs/density_only/seed_2/config.yaml` — Configuration snapshot for this training run.
- `runs/density_only/seed_2/episodes.csv` — Recorded training episode metrics.
- `runs/density_only/seed_2/final_model.zip` — Original saved PPO model and optimizer checkpoint.
- `runs/density_only/seed_2/metadata.json` — Training run metadata.
- `runs/density_then_aggression/seed_0/config.yaml` — Configuration snapshot for this training run.
- `runs/density_then_aggression/seed_0/episodes.csv` — Recorded training episode metrics.
- `runs/density_then_aggression/seed_0/final_model.zip` — Original saved PPO model and optimizer checkpoint.
- `runs/density_then_aggression/seed_0/metadata.json` — Training run metadata.
- `runs/density_then_aggression/seed_1/config.yaml` — Configuration snapshot for this training run.
- `runs/density_then_aggression/seed_1/episodes.csv` — Recorded training episode metrics.
- `runs/density_then_aggression/seed_1/final_model.zip` — Original saved PPO model and optimizer checkpoint.
- `runs/density_then_aggression/seed_1/metadata.json` — Training run metadata.
- `runs/density_then_aggression/seed_2/config.yaml` — Configuration snapshot for this training run.
- `runs/density_then_aggression/seed_2/episodes.csv` — Recorded training episode metrics.
- `runs/density_then_aggression/seed_2/final_model.zip` — Original saved PPO model and optimizer checkpoint.
- `runs/density_then_aggression/seed_2/metadata.json` — Training run metadata.
- `runs/evaluation/pilot.csv` — Pilot evaluation data, excluded from final analysis.
- `runs/evaluation/results.csv` — Final 1,300-episode held-out Town05 evaluation dataset.
- `runs/fixed_hard/seed_0/config.yaml` — Configuration snapshot for this training run.
- `runs/fixed_hard/seed_0/episodes.csv` — Recorded training episode metrics.
- `runs/fixed_hard/seed_0/final_model.zip` — Original saved PPO model and optimizer checkpoint.
- `runs/fixed_hard/seed_0/metadata.json` — Training run metadata.
- `runs/fixed_hard/seed_1/config.yaml` — Configuration snapshot for this training run.
- `runs/fixed_hard/seed_1/episodes.csv` — Recorded training episode metrics.
- `runs/fixed_hard/seed_1/final_model.zip` — Original saved PPO model and optimizer checkpoint.
- `runs/fixed_hard/seed_1/metadata.json` — Training run metadata.
- `runs/fixed_hard/seed_2/config.yaml` — Configuration snapshot for this training run.
- `runs/fixed_hard/seed_2/episodes.csv` — Recorded training episode metrics.
- `runs/fixed_hard/seed_2/final_model.zip` — Original saved PPO model and optimizer checkpoint.
- `runs/fixed_hard/seed_2/metadata.json` — Training run metadata.
- `runs/sanity/seed_0/config.yaml` — Configuration snapshot for this training run.
- `runs/sanity/seed_0/episodes.csv` — Recorded training episode metrics.
- `runs/sanity/seed_0/final_model.zip` — Original saved PPO model and optimizer checkpoint.
- `runs/sanity/seed_0/metadata.json` — Training run metadata.
- `runs/sanity/seed_0_original/config.yaml` — Configuration snapshot for this training run.
- `runs/sanity/seed_0_original/episodes.csv` — Recorded training episode metrics.
- `runs/sanity/seed_0_original/final_model.zip` — Original saved PPO model and optimizer checkpoint.
- `runs/sanity/seed_0_original/metadata.json` — Training run metadata.
- `runs/sanity/seed_0_revised_24576/config.yaml` — Configuration snapshot for this training run.
- `runs/sanity/seed_0_revised_24576/episodes.csv` — Recorded training episode metrics.
- `runs/sanity/seed_0_revised_24576/final_model.zip` — Original saved PPO model and optimizer checkpoint.
- `runs/sanity/seed_0_revised_24576/metadata.json` — Training run metadata.
- `scripts/benchmark.py` — Simulator throughput benchmark.
- `scripts/evaluate_all.ps1` — PowerShell batch evaluation launcher.
- `scripts/test_driver.py` — Driver smoke test.
- `scripts/test_env.py` — Environment smoke test.
- `scripts/test_policy.py` — Policy smoke test.
- `scripts/test_traffic.py` — Traffic spawning smoke test.
- `scripts/train_all.ps1` — PowerShell batch training launcher.
- `src/__init__.py` — Python package initializer.
- `src/analysis/__init__.py` — Python package initializer.
- `src/analysis/analyze.py` — Original empty placeholder module.
- `src/env/__init__.py` — Python package initializer.
- `src/env/carla_env.py` — Gymnasium CARLA environment, observations, rewards and episode logic.
- `src/env/lateral.py` — PID lateral steering controller.
- `src/env/route.py` — Route planning and progress tracking.
- `src/eval/__init__.py` — Python package initializer.
- `src/eval/evaluate.py` — Evaluation runner and rule-based baseline.
- `src/eval/scenarios.py` — Evaluation scenario definitions.
- `src/metrics/__init__.py` — Python package initializer.
- `src/metrics/fault.py` — Heuristic collision responsibility classification.
- `src/metrics/logger.py` — Original empty placeholder module.
- `src/metrics/ttc.py` — Time-to-collision calculation.
- `src/offline_policy.py` — Offline deterministic inference using original PPO actor weights.
- `src/scripts/benchmark.py` — Simulator throughput benchmark.
- `src/scripts/evaluate_all.ps1` — PowerShell batch evaluation launcher.
- `src/scripts/test_driver.py` — Driver smoke test.
- `src/scripts/test_env.py` — Environment smoke test.
- `src/scripts/test_policy.py` — Policy smoke test.
- `src/scripts/test_traffic.py` — Traffic spawning smoke test.
- `src/scripts/train_all.ps1` — PowerShell batch training launcher.
- `src/sim/__init__.py` — Python package initializer.
- `src/sim/server.py` — Original empty placeholder module.
- `src/sim/world.py` — Original empty placeholder module.
- `src/tests/test_curriculum.py` — Curriculum unit tests.
- `src/tests/test_reward.py` — Reward unit tests.
- `src/tests/test_ttc.py` — Time-to-collision unit tests.
- `src/traffic/__init__.py` — Python package initializer.
- `src/traffic/spawner.py` — NPC traffic spawning and aggression settings.
- `src/train/__init__.py` — Python package initializer.
- `src/train/agent.py` — PPO agent configuration, training and prediction wrapper.
- `src/train/curriculum.py` — Curriculum schedule selection.
- `src/train/train.py` — Training entry point and episode logging.
- `tests/test_curriculum.py` — Curriculum unit tests.
- `tests/test_reward.py` — Reward unit tests.
- `tests/test_ttc.py` — Time-to-collision unit tests.

## Contributions

- **Santhosh Uppu:** environment, reward and metrics code, curriculum training, evaluation pipeline, unit tests
- **Mohamed Amine Oulahyane:** ran training and evaluation on GPU
