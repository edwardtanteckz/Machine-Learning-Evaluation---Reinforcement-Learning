import matplotlib.pyplot as plt
import numpy as np
import time

from algo.model_free import (
    run_blackjack_sarsa, run_blackjack_qlearning,
    run_cartpole_sarsa, run_cartpole_qlearning
)
from utils.helper import linear_decay
from utils.cartpole_discretize import build_discretizer

def analyze_sarsa_vs_ql_blackjack(sarsa_cfg, ql_cfg, seeds):
    sarsa_res = run_blackjack_sarsa(cfg=sarsa_cfg, seeds=seeds)
    ql_res = run_blackjack_qlearning(cfg=ql_cfg, seeds=seeds)

    sarsa_res.summary()
    ql_res.summary()
    return sarsa_res, ql_res


def analyze_sarsa_vs_ql_cartpole(sarsa_cfg, ql_cfg, seeds):
    sarsa_res = run_cartpole_sarsa(cfg=sarsa_cfg, seeds=seeds)
    ql_res = run_cartpole_qlearning(cfg=ql_cfg, seeds=seeds)

    sarsa_res.summary()
    ql_res.summary()
    return sarsa_res, ql_res


def analyze_exploration_strategies(config, seeds, window):
    schedules = {
        "Fast decay (5k steps)":   {"epsilon_decay": 5_000},
        "Medium decay (10k steps)": {"epsilon_decay": 10_000},
        "Slow decay (20k steps)":  {"epsilon_decay": 20_000},
    }
    results = {}

    for label, overrides in schedules.items():
        cfg = config
        cfg.update(overrides)
        print(f"\n  Running: {label}")
        res = run_blackjack_qlearning(cfg=cfg, seeds=seeds)
        results[label] = res
        mean_r, std_r = res.final_return()
        print(f"  Final return: {mean_r:.3f} ± {std_r:.3f}")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Exploration Schedule Sensitivity (ε-greedy on Blackjack)", fontsize=14, fontweight="bold")
    colors = ["#e74c3c", "#3498db", "#2ecc71"]
    ax = axes[0]
    steps = np.arange(0, 50_000)

    for (label, overrides), color in zip(schedules.items(), colors):
        eps_curve = [linear_decay(s, 1.0, 0.01, overrides["epsilon_decay"]) for s in steps]
        ax.plot(steps, eps_curve, color=color, linewidth=2, label=label)

    ax.set_title("ε Decay Schedules")
    ax.set_xlabel("Step")
    ax.set_ylabel("ε")
    ax.legend(fontsize=9)
    

    ax = axes[1]
    for (label, _), color in zip(schedules.items(), colors):
        res = results[label]
        kernel = np.ones(window) / window
        mean = np.convolve(res.mean_returns, kernel, mode="same")
        ax.plot(mean, color=color, linewidth=2, label=label)

    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax.set_title("Learning Curves by Exploration Schedule")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Return (smoothed)")
    ax.legend()

    plt.tight_layout()
    plt.savefig("./outputs/blackjack_exploration_analysis.png", dpi=300, bbox_inches="tight")
    plt.close()


def analyze_discretization_ablation(seeds, cartpole_bins, config, clamps):
    ablation_results = []

    for preset, bins in cartpole_bins.items():
        disc = build_discretizer(bins, clamps)
        print(f"\n  Preset='{preset}' bins={bins} → {disc.n_states} states")
        print(disc.bin_edges_report())

        fast_cfg = config
        fast_cfg["n_episodes"] = 15_000
        fast_cfg["bins_preset"] = "fine"

        t0 = time.perf_counter()
        res = run_cartpole_qlearning(cfg=fast_cfg, seeds=seeds)
        wall = time.perf_counter() - t0

        mean_r, std_r = res.final_return(window=500)
        ablation_results.append({
            "preset": preset, "bins": bins, "n_states": disc.n_states,
            "final_return_mean": mean_r, "final_return_std": std_r,
            "wall_time": wall, "result": res
        })
        print(f"    Final return: {mean_r:.2f} ± {std_r:.2f}  wall={wall:.1f}s")

    print(f"\n  {'Preset':<10} {'Bins':<20} {'States':>8} {'Return':>10} {'Std':>8} {'Time(s)':>9}")
    print("  " + "-"*70)
    for res in ablation_results:
        print(f"  {res['preset']:<10} {str(res['bins']):<20} {res['n_states']:>8,} "
              f"{res['final_return_mean']:>10.2f} {res['final_return_std']:>8.2f} "
              f"{res['wall_time']:>9.1f}")

    return ablation_results