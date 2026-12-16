# Green Edge Computing for Latency-Sensitive Applications under Intermittent Renewable Energy

<p align="center">
  <img src="image_journal.png" alt="System model: MAR devices offload jobs to an edge network powered by green energy sources; a DRL agent decides job allocation and migration" width="800">
</p>

## About the Project
This repository contains the simulation code and environments for the paper **"Green Edge Computing for Latency-Sensitive Applications under Intermittent Renewable Energy"** (IEEE Open Journal of the Communications Society, 2026, [doi:10.1109/OJCOMS.2026.3750694](https://doi.org/10.1109/OJCOMS.2026.3750694)).

The project studies Mobile Augmented Reality (MAR) offloading in edge networks powered by intermittent renewable sources. Edge nodes must allocate and migrate compute-intensive, low-latency jobs while balancing service quality, operational cost and carbon footprint (brown energy usage).

The algorithms evaluated are:
- **GreenRL** (proposed): a Deep Reinforcement Learning (DRL) algorithm based on Advantage Actor-Critic (A2C) that dynamically allocates and migrates jobs according to the availability of renewable energy.
- **GreenH** (proposed): a heuristic that allocates and migrates jobs to the reachable node with the most available green energy.
- **CarbonEdge**: a carbon-aware workload placement framework for edge computing [1].
- **CC23**: a DRL (DQN) state-of-the-art algorithm for allocating jobs [2].
- **Solver**: solution of the corresponding optimization problem (SCIP, receding horizon), used as a reference.
- **Random**: sends each job to a random reachable node.
- **Emptier**: sends each job to the reachable node with the lowest load.

Two objective functions are supported: **profit** (P1, revenue minus brown energy cost) and **proportional fairness** (P2, trade-off between revenue and brown energy usage).

## Quick Start
```bash
# 1. Install SCIP (see Installation), then the Python dependencies
pip install -r requirements.txt

# 2. Evaluate the provided models on the standard 7-node scenario
python3 main.py ./experiments_parameters/configuration.yml ./experiments_parameters/7_nodes_experiment_standard_values.yml

# 3. Plot the comparison between algorithms
python3 plotting/plot_bars.py
```
Run all commands from the repository root (the scripts use relative paths).

## Installation
Requirements: **Python 3.11 or 3.12** (tested with 3.12). The exact package versions are pinned in `requirements.txt` (main packages: `stable-baselines3`, `gymnasium`, `torch`, `numpy`, `scipy`, `pyscipopt`).

**Note on SCIP:** `pyscipopt` requires the SCIP Optimization Suite to be installed on your system first. Follow the [official SCIP installation guide](https://scipopt.org/index.php#download) before running `pip install -r requirements.txt`. SCIP is only needed for the Solver benchmark.

## Repository Structure
| Path | Content |
| :--- | :--- |
| `main.py` | Main entry point: training, evaluation and summary of the results |
| `environ.py` | Gymnasium environment of GreenRL (also used by GreenH, Random, Emptier and CarbonEdge) |
| `environ_sota.py` | Gymnasium environment of CC23 [2] |
| `evaluation_algorithms.py` | Evaluation of all algorithms except CC23 |
| `evaluation_sota.py` | Evaluation of CC23 |
| `carbonedge.py` | Implementation of CarbonEdge [1] (Algorithm 1 of the paper) |
| `Solver.py` | SCIP-based optimization solver with a receding-horizon (sliding window) approach |
| `energy_datasets.py` | Green energy traces built from the ELIA solar and wind datasets |
| `auxiliarFunctions.py` | Helper functions |
| `solar_power.csv`, `wind_power.csv` | ELIA renewable generation datasets (solar and wind) |
| `training_GREENRL_parameters.yml`, `training_SOTA_parameters.yml` | Training hyperparameters of GreenRL (A2C) and CC23 (DQN) |
| `experiments_parameters/` | Run configuration and scenario parameter files |
| `test_experiments/` | Trained models and evaluation results for the 7-node scenario |
| `plotting/` | Scripts to generate the figures |

## How to Run the Simulations
`main.py` takes two YAML files:
```bash
python3 main.py <configuration.yml> <scenario_parameters.yml>
```

### 1. Run configuration (`experiments_parameters/configuration.yml`)
Selects which stages to run and the global settings:

| Key | Meaning |
| :--- | :--- |
| `GREENRL_TRAINING`, `SOTA_TRAINING` | Train GreenRL / CC23 (1 = yes) |
| `POLICY_EVALUATION` | Evaluate GreenRL. It also generates the scenario realizations (jobs, delays, green energy) used by all the other algorithms |
| `BASELINES_EVALUATION` | Evaluate Random, Emptier and GreenH |
| `SOTA_EVALUATION`, `CARBONEDGE_EVALUATION`, `SOLVER_EVALUATION` | Evaluate CC23, CarbonEdge, Solver |
| `REVCOST_F` | Objective: `1` = profit (P1), `0` = fairness (P2) |
| `CONTINUAL_LEARNING` | `1` = resume training from the models given in the scenario file |
| `SEED` | Integer to make a run reproducible; `null` = random |

All algorithms are evaluated on the same scenario realizations generated by the GreenRL evaluation. Therefore, `POLICY_EVALUATION` must have been run (in the same run or in a previous one) before evaluating the other algorithms.

**Default run.** The default configuration re-evaluates the baselines, CC23 and CarbonEdge on the scenario realizations stored with the provided GreenRL model (`test_experiments/saved_model_policy_rev_7_nodes`), and prints a summary table.

**Examples.**
Train and evaluate GreenRL with the fairness objective (P2), then evaluate all benchmarks:
```yaml
GREENRL_TRAINING: 1
POLICY_EVALUATION: 1
BASELINES_EVALUATION: 1
SOTA_EVALUATION: 1
CARBONEDGE_EVALUATION: 1
REVCOST_F: 0
```

### 2. Scenario parameters (e.g., `7_nodes_experiment_standard_values.yml`)
Defines the scenario: number of nodes, server capacity, job arrival rate, network rates, economic parameters, objective weights, training length (`NUM_TOT_timesteps`) and evaluation length (`tot_time_evaluation`, `n_real_eval`).
It also contains the names of the trained models to evaluate, i.e., folders inside `test_experiments/`:
```yaml
EXP_GREENRL: 'saved_model_policy_rev_7_nodes'
EXP_SOTA: 'saved_model_sota_rev_7_nodes'
```
When a model is trained, it is saved in a new folder `test_experiments/saved_model<date>_policy` (GreenRL) or `..._sota` (CC23); put that name in the scenario file to evaluate it later.

### Provided trained models
| Folder | Content |
| :--- | :--- |
| `saved_model_policy_rev_7_nodes` | GreenRL, profit objective (P1), with evaluation results of all algorithms |
| `saved_model_policy_fair_7_nodes` | GreenRL, fairness objective (P2), with evaluation results of all algorithms |
| `saved_model_sota_rev_7_nodes`, `saved_model_sota_fair_7_nodes` | CC23 models for P1 and P2 |

To evaluate the P2 models, set `REVCOST_F: 0` and point `EXP_GREENRL`/`EXP_SOTA` to the `fair` folders.

## Outputs and Plotting
- Trained models: `Last_training_model_*.zip` (final model) and `best_model.zip` (best model during training), plus training logs.
- Evaluation results: `results_eval.pkl` (and `results_solver.pkl` for the Solver), saved in the GreenRL model folder.
- A summary table with objective, profit, revenue and cost of each algorithm is printed at the end of each run.

**Note:** results are written in place. Setting `POLICY_EVALUATION: 1` generates new scenario realizations, so the existing `results_eval.pkl` is replaced and an existing `results_solver.pkl` no longer refers to the same realizations (re-run the solver). Copy the folder first if you want to keep the provided results.

Plotting scripts (run from the repository root):
- `plotting/plot_bars.py`: bar plots comparing all algorithms; works directly with the provided 7-node results.
- `plotting/plot_tflops_mbits.py`: performance vs. server capacity and wireless rate; requires the models of the TFLOPS/wireless-rate experiments (folders ending with `policy_<rev|fair>_7_nodes_TF_<tflops>_WIR_<rate>`).
- `plotting/plot_pareto.py`: Pareto analysis; set the list of experiment folders at the bottom of the script.

## Scenario Parameter Files (`experiments_parameters/`)
Unless stated otherwise, the scenarios use 328 TFLOPS servers, wireless rates between 80 and 200 Mbps, revenue factor 10, cost factor 15 and `rho_r` = 0.4.

**Scalability**
| File | Nodes | Arrival rate (jobs/slot) |
| :--- | :---: | :---: |
| `3_nodes_experiment_standard_values.yml` | 3 | 1 |
| `5_nodes_experiment_standard_values.yml` | 5 | 1.666 |
| `7_nodes_experiment_standard_values.yml` | 7 | 2.33 |
| `10_nodes_experiment_standard_values.yml` | 10 | 3.33 |
| `15_nodes_experiment_standard_values.yml` | 15 | 5 |
| `20_nodes_experiment_standard_values.yml` | 20 | 6.66 |

**High load** (5 nodes, arrival rate 2)
| File | Revenue factor | Cost factor |
| :--- | :---: | :---: |
| `5_nodes_experiment_standard_values_high_load_ratio_standard.yml` | 10 | 15 |
| `5_nodes_experiment_standard_values_high_load_ratio_1.yml` | 10 | 10 |

**Revenue/cost ratio** (3 nodes)
| File | Revenue factor | Cost factor |
| :--- | :---: | :---: |
| `3_nodes_experiment_standard_values_ratio_05.yml` | 10 | 20 |
| `3_nodes_experiment_standard_values_ratio_13.yml` | 13 | 10 |
| `3_nodes_experiment_standard_values_ratio_2.yml` | 10 | 5 |

**Fairness weight `rho_r`** (3 nodes): `3_nodes_experiment_standard_values_rho_r_<XX>.yml` with `rho_r` = 0.1, 0.3, 0.5, 0.7, 0.9. Higher values give more weight to revenue with respect to brown energy saving in the fairness objective (P2).

**Server capacity and wireless rate** (7 nodes): `7_nodes_experiment_standard_values_TF_<tflops>_WIR_<rate>.yml`, with server capacity of 243, 328 or 410 TFLOPS and wireless rate level `<rate>`:

| `WIR_` level | 100 | 120 | 140 | 160 | 180 | 200 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Min–max wireless rate (Mbps) | 50–150 | 60–180 | 70–210 | 80–240 | 90–270 | 100–300 |

## References
- **[1]** L. Wu, W. A. Hanafy, A. Souza, K. Nguyen, J. Harkes, D. Irwin, M. Satyanarayanan, and P. Shenoy, "CarbonEdge: Leveraging Mesoscale Spatial Carbon-Intensity Variations for Low Carbon Edge Computing," in Proc. 34th Int. Symp. High-Performance Parallel and Distributed Computing (HPDC '25), ACM, 2025, Article 12, pp. 1–13. https://doi.org/10.1145/3731545.3731576
- **[2]** E. Karimi, Y. Chen, and B. Akbari, "Task offloading in vehicular edge computing networks via deep reinforcement learning," Comput. Commun., vol. 189, pp. 193–204, 2022.

## Citation
If you find this code useful in your research, please cite our paper:
```bibtex
@ARTICLE{Spinelli2026,
  author={Spinelli, Francesco and Bazco-Nogueras, Antonio and Mancuso, Vincenzo},
  journal={IEEE Open Journal of the Communications Society},
  title={Green Edge Computing for Latency-Sensitive Applications Under Intermittent Renewable Energy},
  year={2026},
  volume={7},
  number={},
  pages={14908-14927},
  keywords={Renewable energy sources;Energy;Modeling;Algorithms;Renewable energy;Timing;Augmented reality;Carbon footprint;Green energy;Joining processes;Carbon footprint;deep reinforcement learning;edge computing;green computing;green energy;mobile augmented reality},
  doi={10.1109/OJCOMS.2026.3750694}}
```

## License
This project is licensed under the MIT License. See [LICENSE](LICENSE).
