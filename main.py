import os
import torch
import yaml

from algo.analysis import (
    analyze_sarsa_vs_ql_blackjack, analyze_exploration_strategies,
    analyze_sarsa_vs_ql_cartpole, analyze_discretization_ablation
)
from algo.dynamic_programming import run_blackjack_vipi, run_cartpole_vipi
from algo.hyperparam_search import search_hyperparam_blackjack, search_hyperparam_cartpole
from utils.eda import explore_blackjack_eda, explore_cartpole_eda
from utils.helper import set_global_seed
from utils.visualization import (
    plot_hyperparam_results, plot_dp_convergence, plot_blackjack_policy,
    plot_learning_curves, plot_delta_q, plot_cartpole_episode_length,
    plot_discretization_ablation
)

import warnings
warnings.filterwarnings("ignore")


def main():
    print("="*60)
    print("Initialization...")
    print("="*60)

    filepath = os.path.join(os.path.abspath(os.path.dirname(__file__)), 'config/config.yaml')
    with open(filepath, 'r') as config_file:
        config = yaml.safe_load(config_file)

    gpu_info = ('cuda' if torch.cuda.is_available() else "cpu")
    config['DEVICE'] = gpu_info
    seeds = list(config['SEEDS'])
    set_global_seed(seeds[0])

    cartpole_bins = {k: tuple(v) for k, v in config['CARTPOLE_BINS'].items()}
    cartpole_clamps = [tuple(pair) for pair in config['CARTPOLE_CLAMPS']]

    print(f"\nDevice: {torch.cuda.get_device_name(0)}")
    print(f"Model Configuration:\n {config}\n")

    print("="*60)
    print("Exploratory Data Analysis...")
    print("="*60)
    explore_blackjack_eda(config)
    explore_cartpole_eda(config)

    print("="*60)
    print("Hyperparameter Tuning...")
    print("="*60)
    hyperparameters = {}
    param1 = search_hyperparam_blackjack()
    param2 = search_hyperparam_cartpole()
    hyperparameters = {**param1, **param2}
    plot_hyperparam_results(hyperparameters)


    print()
    print("="*60)
    print("VI/PI Blackjack Evaluation...")
    print("="*60)

    best_cfg = hyperparameters["vi_blackjack"].best_cfg
    gamma = best_cfg.get("gamma", config["DYNAMIC_PROGRAMMING"]["gamma"])
    theta = best_cfg.get("theta", config["DYNAMIC_PROGRAMMING"]["theta"])
    vi_blackjack_score = run_blackjack_vipi(gamma, theta, seeds[0], "Value Iteration")
    
    best_cfg = hyperparameters["pi_blackjack"].best_cfg
    gamma = best_cfg.get("gamma", config["DYNAMIC_PROGRAMMING"]["gamma"])
    theta = best_cfg.get("theta", config["DYNAMIC_PROGRAMMING"]["theta"])
    pi_blackjack_score = run_blackjack_vipi(gamma, theta, seeds[0], "Policy Iteration")
    
    vi_blackjack_score.print_summary()
    pi_blackjack_score.print_summary()
    plot_dp_convergence(vi_blackjack_score, pi_blackjack_score, env_name="Blackjack-v1")
    plot_blackjack_policy(vi_blackjack_score, title="Value Iteration Policy")
    plot_blackjack_policy(pi_blackjack_score, title="Policy Iteration Policy")


    print()
    print("="*60)
    print("VI/PI CartPole Evaluation...")
    print("="*60)

    best_cfg = hyperparameters["vi_cartpole"].best_cfg
    gamma = best_cfg.get("gamma", config["DYNAMIC_PROGRAMMING"]["gamma"])
    theta = best_cfg.get("theta", config["DYNAMIC_PROGRAMMING"]["theta"])
    bins_preset = best_cfg.get("bins_preset", config["CARTPOLE_BINS"]['fine'])
    vi_cartpole_score = run_cartpole_vipi(bins_preset, gamma, theta, 20000, 
                                          seeds[0], cartpole_clamps, cartpole_bins, "Value Iteration")
    
    best_cfg = hyperparameters["pi_cartpole"].best_cfg
    gamma = best_cfg.get("gamma", config["DYNAMIC_PROGRAMMING"]["gamma"])
    theta = best_cfg.get("theta", config["DYNAMIC_PROGRAMMING"]["theta"])
    bins_preset = best_cfg.get("bins_preset", config["CARTPOLE_BINS"]['fine'])
    pi_cartpole_score = run_cartpole_vipi(bins_preset, gamma, theta, 20000, 
                                          seeds[0], cartpole_clamps, cartpole_bins, "Policy Iteration")
    
    vi_cartpole_score.print_summary()
    pi_cartpole_score.print_summary()
    plot_dp_convergence(vi_cartpole_score, pi_cartpole_score, env_name=f"CartPole-v1 [{bins_preset}]")


    print()
    print("="*60)
    print("SARSA vs Q-Learning Blackjack Evaluation...")
    print("="*60)

    sarsa_cfg = config['SARSA_HYPERPARAMS'] | hyperparameters["sarsa_blackjack"].best_cfg
    ql_cfg = config['QLEARNING_HYPERPARAMS'] | hyperparameters["ql_blackjack"].best_cfg
    sarsa_result, ql_result = analyze_sarsa_vs_ql_blackjack(sarsa_cfg, ql_cfg, seeds)
    analyze_exploration_strategies(ql_cfg, seeds[:2], 500)

    plot_learning_curves([sarsa_result, ql_result], 500, "Blackjack — Learning Curves (SARSA vs Q-Learning)")
    plot_delta_q([sarsa_result, ql_result], 200,
                 "Blackjack — ΔQ Convergence Diagnostic", "./outputs/blackjack_delta_q_convergence.png")


    print("="*60)
    print("SARSA vs Q-Learning CartPole Evaluation...")
    print("="*60)

    sarsa_cfg = config['SARSA_HYPERPARAMS'] | hyperparameters["sarsa_cartpole"].best_cfg
    ql_cfg = config['QLEARNING_HYPERPARAMS'] | hyperparameters["ql_cartpole"].best_cfg
    sarsa_result, ql_result = analyze_sarsa_vs_ql_cartpole(sarsa_cfg, ql_cfg, seeds)

    plot_cartpole_episode_length([sarsa_result, ql_result], 200)
    plot_delta_q([sarsa_result, ql_result], 200,
                 "CartPole ΔQ", "./outputs/cartpole_delta_q_convergence.png")
    

    ablation_results = analyze_discretization_ablation(seeds, cartpole_bins, config['QLEARNING_HYPERPARAMS'], cartpole_clamps)
    plot_discretization_ablation(ablation_results)

if __name__ == "__main__":
    main()