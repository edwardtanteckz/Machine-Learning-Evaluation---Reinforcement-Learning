import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from bettermdptools.envs.blackjack_wrapper import BlackjackWrapper

from utils.helper import aggregate_runs

COLORS = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6", "#e67e22"]


def plot_hyperparam_results(search_results):
    ordered_keys = [[("vi_blackjack",    "VI / Blackjack"),
        ("pi_blackjack",    "PI / Blackjack"),
        ("sarsa_blackjack", "SARSA / Blackjack"),
        ("ql_blackjack",    "Q-Learn / Blackjack")],
        [("vi_cartpole",     "VI / CartPole"),
        ("pi_cartpole",     "PI / CartPole"),
        ("sarsa_cartpole",  "SARSA / CartPole"),
        ("ql_cartpole",     "Q-Learn / CartPole")]
    ]

    ncols, nrows = 2, 2
    stage_colors = {1: COLORS[0], 2: COLORS[5], 3: COLORS[2]}
    stage_markers = {1: "o", 2: "s", 3: "^"}

    for i, env_methods in enumerate(ordered_keys):
        fig, axes = plt.subplots(nrows, ncols, figsize=(12,10))
        env = 'Blackjack' if i == 0 else 'CartPole'
        fig.suptitle(f"Hyperparameter Search Results — All Methods × {env}",
                    fontsize=16, fontweight="bold", y=0.99)

        count = 0
        for (key, title) in env_methods:
            j = count // ncols
            k = count % nrows

            result = search_results[key]
            log = result.search_log
            is_rl = result.method in ("SARSA", "Q-Learning")

            x_vals, xlabel = [], ""
            for entry in log:
                cfg = entry["cfg"]
                if is_rl:
                    x_vals.append(cfg.get("alpha_init", np.nan))
                    xlabel = "alpha_init"
                else:
                    x_vals.append(cfg.get("theta", np.nan))
                    xlabel = "theta"

            scores = [e["score"] for e in log]
            stages = [e["stage"] for e in log]

            for stage in (1, 2, 3):
                idx = [i for i, s in enumerate(stages) if s == stage]
                if not idx:
                    continue
                xs = [x_vals[i] for i in idx]
                ys = [scores[i]  for i in idx]
                axes[j, k].scatter(xs, ys,
                            color=stage_colors[stage], marker=stage_markers[stage],
                            s=55, alpha=0.85, edgecolors="white", linewidths=0.4,
                            label=f"Stage {stage}")

            best_score = result.best_score()
            axes[j, k].axhline(best_score, color="#e74c3c", linestyle="--",
                           linewidth=1.2, alpha=0.7, label=f"Best={best_score:.3f}")

            axes[j, k].set_xscale("log")
            axes[j, k].set_title(title, fontsize=12, fontweight="bold")
            axes[j, k].set_xlabel(xlabel) 
            axes[j, k].set_ylabel("Score")
            axes[j, k].legend(fontsize=7, loc="lower right")

            best_gamma = result.best_cfg.get("gamma", None)
            if best_gamma is not None:
                axes[j, k].text(0.03, 0.97, f"γ*={best_gamma:.4f}",
                                transform=axes[j, k].transAxes, fontsize=8,
                                va="top", color="#2c3e50",
                                bbox=dict(boxstyle="round,pad=0.2",
                                        facecolor="wheat", alpha=0.6))
            count += 1

        plt.tight_layout()
        save_path = f"./outputs/hyperparam_search_{env.lower()}.png"
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()


def plot_dp_convergence(results_vi, results_pi, env_name=""):
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    figure.suptitle(f"DP Convergence — {env_name or results_vi.env_name}",
                    fontsize=16, fontweight="bold")

    for ax, res, color, label in zip(
        axes, [results_vi, results_pi], ["#3498db", "#e74c3c"],
        ["Value Iteration", "Policy Iteration"]
    ):
        dh = np.array(res.delta_history, dtype=float)
        nonzero_mask = dh > 1e-15

        if nonzero_mask.any():
            last_idx = int(np.where(nonzero_mask)[0][-1])
            dh_plot = dh[:last_idx + 2]
        else:
            dh_plot = dh

        dh_plot = np.clip(dh_plot, 1e-12, None)
        converged_at = len(dh_plot)
        iters = np.arange(1, len(dh_plot) + 1)

        ax.semilogy(iters, dh_plot, color=color, linewidth=2)
        ax.set_title(f"{label}  (converged @ iter {converged_at},  {res.wall_time:.3f}s)")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("max |ΔV| (log scale)")
        ax.axhline(1e-8, color="gray", linestyle="--", alpha=0.7, label="θ = 1e-8")
        ax.legend()
        ax.text(0.50, 0.88,
                f"converged iter = {converged_at}\nfull budget = {res.n_iters}\ntime = {res.wall_time:.3f}s",
                transform=ax.transAxes, fontsize=9,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.6))

    plt.tight_layout()
    save_path = f"./outputs/dp_convergence_{env_name.lower().replace(' ', '_')}.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_blackjack_policy(dp_result, title="Policy Heatmap"):
    env = gym.make("Blackjack-v1")
    wrapped = BlackjackWrapper(env)
    grids = {}
    policy = dp_result.policy
    if not isinstance(policy, dict):
        policy = {i: int(policy[i]) for i in range(len(policy))}

    for usable_ace in [False, True]:
        grid = np.full((18, 10), np.nan)
        for p in range(4, 22):
            for d in range(1, 11):
                try:
                    state = wrapped._transform_obs((p, d, usable_ace))
                    if state in policy:
                        grid[p - 4, d - 1] = policy[state]
                except Exception:
                    pass
        grid = np.where(np.isnan(grid), 0, grid)
        grids[usable_ace] = grid
    env.close()

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    fig.suptitle(f"{title} — {dp_result.algorithm} on Blackjack-v1",
                 fontsize=14, fontweight="bold")

    for ax, (ace, grid) in zip(axes, grids.items()):
        sns.heatmap(grid, ax=ax,
                    cmap=["#e74c3c", "#2ecc71"],
                    linewidths=0.3, linecolor="gray",
                    xticklabels=list(range(1, 11)),
                    yticklabels=list(range(4, 22)),
                    cbar_kws={"ticks": [0, 1], "label": "0=Stick  1=Hit"},
                    vmin=0, vmax=1)
        ax.set_title(f"{'Usable Ace' if ace else 'No Usable Ace'}")
        ax.set_xlabel("Dealer Showing")
        ax.set_ylabel("Player Sum")
        ax.invert_yaxis()

    plt.tight_layout()
    save_path = f"./outputs/blackjack_{dp_result.algorithm.replace(' ', '_')}.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def _smooth(arr, window):
    s = pd.Series(np.asarray(arr, dtype=float))
    return s.rolling(window=window, min_periods=1).mean().to_numpy()


def plot_learning_curves(results, window, title):
    _, ax = plt.subplots(figsize=(12, 5))
    ax.set_title(title, fontsize=13, fontweight="bold")

    for res, color in zip(results, COLORS):
        smoothed_per_seed = [_smooth(r.returns, window) for r in res.results]
        max_len = max(len(s) for s in smoothed_per_seed)
        padded = np.array([np.pad(s, (0, max_len - len(s)), mode="edge")
                            for s in smoothed_per_seed])

        mean = padded.mean(axis=0)
        lower = np.percentile(padded, 25, axis=0)
        upper = np.percentile(padded, 75, axis=0)
        eps = np.arange(len(mean))

        ax.plot(eps, mean, color=color, linewidth=2,
                label=f"{res.algorithm} ({res.env_name})")
        ax.fill_between(eps, lower, upper, alpha=0.25, color=color)

    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Return (smoothed, window={window})")
    ax.legend()

    plt.tight_layout()
    save_path = "./outputs/blackjack_learning_curve.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_delta_q(results, window, title, save_path):
    colors = COLORS[0:4]
    _, ax = plt.subplots(figsize=(12, 4))
    ax.set_title(title, fontsize=12, fontweight="bold")

    for res, color in zip(results, colors):
        smoothed_per_seed = [_smooth(r.delta_Q, window) for r in res.results]
        mean, lower, upper = aggregate_runs(smoothed_per_seed)
        eps = np.arange(len(mean))

        ax.semilogy(eps, np.clip(mean, 1e-10, None), color=color,
                    linewidth=2, label=f"{res.algorithm}")
        ax.fill_between(eps, np.clip(lower, 1e-10, None),
                        np.clip(upper, 1e-10, None), alpha=0.2, color=color)

    ax.set_xlabel("Episode")
    ax.set_ylabel("max |ΔQ| (log scale)")
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_cartpole_episode_length(multi_results_list, window):
    colors = COLORS[0:4]
    _, ax = plt.subplots(figsize=(12, 5))
    ax.set_title("CartPole — Episode Length over Training (Solved = 500)", fontsize=14, fontweight="bold")

    for res, color in zip(multi_results_list, colors):
        mean = _smooth(res.mean_returns, window)
        lower = _smooth(res.lower_returns, window)
        upper = _smooth(res.upper_returns, window)
        eps = np.arange(len(mean))

        ax.plot(eps, mean, color=color, linewidth=2,
                label=f"{res.algorithm} {res.env_name}")
        ax.fill_between(eps, lower, upper, alpha=0.2, color=color)

    ax.axhline(500, color="gold", linestyle="--", linewidth=2, label="Solved threshold (500 steps)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode Length (steps)")
    ax.legend()

    plt.tight_layout()
    save_path = "./outputs/cartpole_episode_length.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_discretization_ablation(ablation_results):
    presets = [r["preset"] for r in ablation_results]
    n_states = [r["n_states"] for r in ablation_results]
    means = [r["final_return_mean"] for r in ablation_results]
    stds = [r["final_return_std"] for r in ablation_results]
    times = [r["wall_time"] for r in ablation_results]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("CartPole Discretization Ablation", fontsize=14, fontweight="bold")

    ax = axes[0]
    ax.errorbar(n_states, means, yerr=stds, fmt="o-", color=COLORS[0],
                linewidth=2, capsize=5, markersize=8)
    for x, y, p in zip(n_states, means, presets):
        ax.annotate(p, (x, y), textcoords="offset points", xytext=(5, 5), fontsize=9)
    ax.set_xlabel("Number of Discrete States")
    ax.set_ylabel("Final Mean Return")
    ax.set_title("Performance vs. State Space Size")

    ax = axes[1]
    ax.bar(presets, times, color=COLORS[1], alpha=0.85)
    ax.set_xlabel("Discretization Preset")
    ax.set_ylabel("Wall-clock Time (s)")
    ax.set_title("Compute Cost vs. Discretization")

    plt.tight_layout()
    save_path = "./outputs/cartpole_discretization_ablation.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()