import gymnasium as gym
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import warnings
warnings.filterwarnings("ignore")


def generate_sample_observations(env_name, n_episodes=5, seed=42):
    env = gym.make(env_name)
    env.reset(seed=seed)
    samples, all_states = [], []

    f_cart = True if env_name == "CartPole-v1" else False

    for ep in range(n_episodes):
        obs, _ = env.reset()
        done = False
        steps = 0
        total_r = 0
        while not done:
            all_states.append(obs.copy()) if f_cart else None
            action = env.action_space.sample()
            obs, r, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
            total_r += r
        
        if f_cart:
            samples.append({"episode": ep, "steps": steps, "total_reward": steps})
        else:
            samples.append({
                "episode": ep, "steps": steps, "reward": total_r,
                "player_sum": obs[0], "dealer_card": obs[1], "usable_ace": obs[2]
            })

    df = pd.DataFrame(samples)
    if f_cart:
        df_states = pd.DataFrame(all_states, columns=["cart_pos", "cart_vel", "pole_angle", "pole_ang_vel"])
    else:
        df_states = None

    return df, df_states


def plot_blackjack_eda(config):
    df, _ = generate_sample_observations("Blackjack-v1", n_episodes=5000, seed=config['SEEDS'][0])
    fig, axes = plt.subplots(3, 2, figsize=(10, 12))
    fig.suptitle("Blackjack-v1 — Exploratory Data Analysis", fontsize=16, fontweight="bold")

    rewards = df['reward'].value_counts().sort_index()
    colors = ["#e74c3c", "#95a5a6", "#2ecc71", "#f39c12"]
    axes[0, 0].bar(rewards.index, rewards.values, color=colors)
    axes[0, 0].set_title("Reward Distribution", fontsize=12, fontweight="bold")
    axes[0, 0].set_xlabel("Reward")
    axes[0, 0].set_ylabel("Frequency")
    bars = axes[0, 0].containers[0]
    axes[0, 0].bar_label(bars, fmt='%.1f%%', labels=[f"{(v/len(df)*100):.1f}%" for v in rewards.values], padding=1)
    axes[0, 0].set_ylim([0, max(rewards.values)*1.1])

    ace_rewards = df.groupby("usable_ace")["reward"].value_counts(normalize=True).unstack(fill_value=0)
    ace_rewards.plot(kind="bar", color=colors[0:3], ax=axes[0, 1])
    axes[0, 1].set_title("Outcome by Usable Ace", fontsize=12, fontweight="bold")
    axes[0, 1].set_xlabel("Usable Ace")
    axes[0, 1].set_ylabel("Proportion")
    axes[0, 1].set_xticklabels(["No Ace", "Usable Ace"], rotation=0)
    axes[0, 1].legend(title = "Reward", loc = "upper right")

    axes[1, 0].hist(df["steps"], bins=10, color="#3498db")
    axes[1, 0].set_title("Episode Length Distribution", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("Steps")
    axes[1, 0].set_ylabel("Frequency")
    axes[1, 0].axvline(df["steps"].mean(), color="red", linestyle="--", label=f"Mean={df['steps'].mean():.1f}")
    axes[1, 0].legend()

    pivot = df.groupby(["player_sum", "dealer_card"]).size().unstack(fill_value=0)
    sns.heatmap(pivot, ax = axes[1, 1], cmap = "Blues", cbar_kws = {"label": "Visits"})
    axes[1, 1].set_title("State Visitation Heatmap", fontsize=12, fontweight="bold")
    axes[1, 1].set_xlabel("Dealer Card")
    axes[1, 1].set_ylabel("Player Sum")

    axes[2, 0].set_visible(False); axes[2, 1].set_visible(False)
    ax = plt.subplot(3, 1, 3)
    win_by_sum = df.groupby("player_sum")["reward"].apply(lambda x: (x > 0).sum() / len(x)).reset_index()
    win_by_sum.columns = ["player_sum", "win_rate"]
    ax.bar(win_by_sum["player_sum"], win_by_sum["win_rate"], color=plt.cm.RdYlGn(win_by_sum["win_rate"]))
    ax.set_title("Win Rate by Final Player Sum", fontsize=12, fontweight="bold")
    ax.set_xlabel("Player Sum")
    ax.set_ylabel("Win Rate")
    ax.set_xlim([2, win_by_sum["player_sum"].max() + 1]) 

    plt.tight_layout()
    save_path = './outputs/blackjack_eda.png'
    plt.savefig(save_path, dpi=300, bbox_inches="tight")


def explore_blackjack_eda(config):
    env = gym.make("Blackjack-v1")
    seed = config['SEEDS'][0]
    obs, _ = env.reset(seed=seed)

    print(f'''\nBLACKJACK-v1  MDP STRUCTURE
    Observation space  : {env.observation_space}
                         (Player Sum, Dealer Card, Usable Ace)
    State Space        : Discrete - 360 (Player Sum [4:21], Dealer Card [1:10], Usable Ace [True/False])
    Sample observation : {obs}

    Action Space       : {env.action_space} (0 = Stick, 1 = Hit)
    Reward Structure   : +1 for Winning, +1.5 for Natural Blackjack, -1 for Losing, 0 for Draw
    Stochasticity      : Yes - Dealer's hidden card and player's card draws are random
    Episode Type       : Episodic (ends when player sticks OR busts)
    ''')
    env.close()
    plot_blackjack_eda(config)


def plot_cartpole_eda(config):
    df, df_states = generate_sample_observations("CartPole-v1", n_episodes=2000, seed=config['SEEDS'][0])
    fig = plt.figure(figsize=(10, 18))
    fig.suptitle("CartPole-v1 — Exploratory Data Analysis", fontsize=16, fontweight="bold", y=0.99)
    gs = gridspec.GridSpec(4, 2, figure=fig)

    feature_names = ["cart_pos", "cart_vel", "pole_angle", "pole_ang_vel"]
    colors = ["#3498db", "#e67e22", "#e74c3c", "#9b59b6"]
    clamp_labels = ["Cart Position", "Cart Velocity", "Pole Angle (rad)", "Pole Ang. Velocity"]

    for i, (feat, color, label) in enumerate(zip(feature_names, colors, clamp_labels)):
        lo, hi = config['CARTPOLE_CLAMPS'][i][0], config['CARTPOLE_CLAMPS'][i][1]
        row, col = format(i, '02b')[0], format(i, '02b')[1]
        ax = fig.add_subplot(gs[int(row), int(col)])
        ax.hist(df_states[feat], bins=50, color=color, edgecolor="white", alpha=0.85)
        ax.axvline(lo, color="red", linestyle="--", linewidth=1.5)
        ax.axvline(hi, color="red", linestyle="--", linewidth=1.5)
        ax.set_title(label, fontsize=12, fontweight="bold")
        ax.set_xlabel("Value")
        ax.set_ylabel("Frequency")

    ax = fig.add_subplot(gs[2, 0:2])
    ax.hist(df["steps"], bins=40, color="#2ecc71", edgecolor="white")
    ax.set_title("Episode Length Distribution", fontsize=12, fontweight="bold")
    ax.set_xlabel("Steps Survived")
    ax.set_ylabel("Count")
    ax.axvline(df["steps"].mean(), color="red", linestyle="--",
               label=f"Mean = {df['steps'].mean():.1f}")
    ax.axvline(500, color="orange", linestyle="--", label="Solved threshold (500)")
    ax.legend()

    ax = fig.add_subplot(gs[3, 0:2])
    sc = ax.hexbin(df_states["pole_angle"], df_states["pole_ang_vel"], gridsize=40, cmap="plasma", mincnt=1)
    fig.colorbar(sc, ax=ax, label="Count")
    ax.set_title("Phase Portrait: Pole Angle vs Angular Velocity", fontsize=12, fontweight="bold")
    ax.set_xlabel("Pole Angle (rad)"); ax.set_ylabel("Pole Angular Velocity")
    for v in [-0.2, 0.2]:
        ax.axvline(v, color="cyan", linestyle="--", alpha=0.8, linewidth=1.5)
    for v in [-3.5, 3.5]:
        ax.axhline(v, color="lime", linestyle="--", alpha=0.8, linewidth=1.5)

    plt.tight_layout()
    save_path = './outputs/cartpole_eda.png'
    plt.savefig(save_path, dpi=300, bbox_inches="tight")


def explore_cartpole_eda(config):
    env = gym.make("CartPole-v1")
    seed = config['SEEDS'][0]
    obs, _ = env.reset(seed=seed)
    os_low, os_high = env.observation_space.low, env.observation_space.high

    print(f'''CARTPOLE-v1  MDP STRUCTURE
    Observation space  : {env.observation_space}
                         (Cart Position, Cart Velocity, Pole Angle, Pole Angular Velocity)
    State Space        : Continuous - R^4 (Requires discretization for tabular methods)
    Sample observation : {obs}

    Action Space       : {env.action_space} (0 = Push Left, 1 = Push Right)
    Reward Structure   : +1 per step survived
    Stochasticity      : No - Deterministic dynamics given current state and action
    Episode Type       : Episodic (max 500 steps = solved OR episode ends if |pole| > 12° OR |pos| > 2.4)
    
    Feature ranges:
        Cart Position       : [{os_low[0]:.2f}, {os_high[0]:.2f}] clamped to {config['CARTPOLE_CLAMPS'][0]} -- 3 to 5 bins
        Cart Velocity       : [{os_low[1]:.3e}, {os_high[1]:.3e}] clamped to {config['CARTPOLE_CLAMPS'][1]} -- 3 to 7 bins
        Pole Angle          : [{os_low[2]:.2f}, {os_high[2]:.2f}] clamped to {config['CARTPOLE_CLAMPS'][2]} -- 6 to 12 bins
        Pole Angular Vel.   : [{os_low[3]:.3e}, {os_high[3]:.3e}] clamped to {config['CARTPOLE_CLAMPS'][3]} -- 6 to 12 bins
    ''')
    env.close()
    plot_cartpole_eda(config)


if __name__ == "__main__":
    import os
    import yaml
    filepath = os.path.join(os.path.abspath(os.path.dirname(__file__)), '../config/config.yaml')
    with open(filepath, 'r') as config_file:
        config = yaml.safe_load(config_file)
    print(f"Model Configuration:\n {config}\n")
    
    explore_blackjack_eda(config)
    explore_cartpole_eda(config)