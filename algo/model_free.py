import gymnasium as gym
import numpy as np
import os
import time
import yaml

from bettermdptools.envs.blackjack_wrapper import BlackjackWrapper

from utils.helper import aggregate_runs, set_global_seed, epsilon_greedy, linear_decay
from utils.cartpole_discretize import build_discretizer

filepath = os.path.join(os.path.abspath(os.path.dirname(__file__)), '../config/config.yaml')
with open(filepath, 'r') as config_file:
    config = yaml.safe_load(config_file)

CARTPOLE_BINS = {k: tuple(v) for k, v in config['CARTPOLE_BINS'].items()}
CARTPOLE_CLAMPS = [tuple(pair) for pair in config['CARTPOLE_CLAMPS']]


class RLResult:
    def __init__(self, algorithm, env_name, Q, returns, delta_Q,
                 wall_time, config, seed):
        self.algorithm  = algorithm
        self.env_name   = env_name
        self.Q          = Q
        self.returns    = returns
        self.delta_Q    = delta_Q
        self.wall_time  = wall_time
        self.config     = config
        self.seed       = seed


class MultiSeedResult:
    def __init__(self, algorithm, env_name, results, config):
        self.algorithm  = algorithm
        self.env_name   = env_name
        self.results    = results    # list of RLResult
        self.config     = config
        self.seeds      = [r.seed for r in results]

        returns_list = [r.returns for r in results]
        self.mean_returns, self.lower_returns, self.upper_returns = aggregate_runs(returns_list)
        dq_list = [r.delta_Q for r in results]
        self.mean_dQ, self.lower_dQ, self.upper_dQ = aggregate_runs(dq_list)

    def final_return(self, window=500):
        vals = [np.mean(r.returns[-window:]) if len(r.returns) >= window
                else np.mean(r.returns) for r in self.results]
        return np.mean(vals), np.std(vals)

    def summary(self):
        mean_r, std_r = self.final_return()
        total_time = sum(r.wall_time for r in self.results)
        print(f"\n{'─'*55}")
        print(f"  {self.algorithm} on {self.env_name}  ({len(self.seeds)} seeds)")
        print(f"{'─'*55}")
        print(f"  Seeds          : {self.seeds}")
        print(f"  Final Return   : {mean_r:.3f} ± {std_r:.3f}")
        print(f"  Total wall-clock: {total_time:.1f}s")


class DiscretizedCartPole:
    def __init__(self, discretizer):
        self.env = gym.make("CartPole-v1")
        self.disc = discretizer
        self.action_space = self.env.action_space

    def reset(self):
        obs, info = self.env.reset()
        return self.disc.discretize(obs), info

    def step(self, action):
        obs, r, terminated, truncated, info = self.env.step(action)
        s = self.disc.discretize(obs)
        return s, r, terminated, truncated, info

    def close(self):
        self.env.close()


def _get_alpha_eps(step, cfg, type):
    if type == "alpha":
        return linear_decay(step, cfg["alpha_init"], cfg["alpha_min"], cfg["n_episodes"])
    else:
        return linear_decay(step, cfg["epsilon_init"], cfg["epsilon_min"], cfg["epsilon_decay"])


def _run_sarsa_single(env_factory, n_states, n_actions, cfg, seed):
    set_global_seed(seed)
    env = env_factory()

    Q = np.zeros((n_states, n_actions))
    returns, delta_Q = [], []
    total_steps = 0
    t0 = time.perf_counter()

    for ep in range(cfg["n_episodes"]):
        obs, _ = env.reset()
        a = epsilon_greedy(Q[obs], _get_alpha_eps(total_steps, cfg, "epsilon"))
        ep_return = 0.0
        Q_old = Q.copy()

        for _ in range(cfg["max_steps"]):
            obs2, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            ep_return += r
            total_steps += 1

            eps = _get_alpha_eps(total_steps, cfg, "epsilon")
            a2 = epsilon_greedy(Q[obs2], eps)
            alpha = _get_alpha_eps(ep, cfg, "alpha")

            td_target = r + cfg["gamma"] * Q[obs2, a2] * (not done)
            Q[obs, a] += alpha * (td_target - Q[obs, a])
            obs, a = obs2, a2
            if done:
                break
        returns.append(ep_return)
        delta_Q.append(np.max(np.abs(Q - Q_old)))

    env.close()
    elapsed = time.perf_counter() - t0
    return RLResult("SARSA", env.unwrapped.spec.id if hasattr(env, 'unwrapped') else "env",
                    Q, returns, delta_Q, elapsed, cfg, seed)


def _run_qlearning_single(env_factory, n_states, n_actions, cfg, seed):
    set_global_seed(seed)
    env = env_factory()

    Q1 = np.zeros((n_states, n_actions))
    returns, delta_Q = [], []
    total_steps = 0
    t0 = time.perf_counter()

    for ep in range(cfg["n_episodes"]):
        obs, _ = env.reset()
        ep_return = 0.0
        Q_old = Q1.copy()

        for _ in range(cfg["max_steps"]):
            eps = _get_alpha_eps(total_steps, cfg, "epsilon")
            a = epsilon_greedy(Q1[obs], eps)

            obs2, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            ep_return += r
            total_steps += 1
            alpha = _get_alpha_eps(ep, cfg, "alpha")

            td_target = r + cfg["gamma"] * np.max(Q1[obs2]) * (not done)
            Q1[obs, a] += alpha * (td_target - Q1[obs, a])
            obs = obs2
            if done:
                break
        returns.append(ep_return)
        delta_Q.append(np.max(np.abs(Q1 - Q_old)))

    env.close()
    elapsed = time.perf_counter() - t0
    return RLResult("Q-Learning", env.unwrapped.spec.id if hasattr(env, 'unwrapped') else "env",
                    Q1, returns, delta_Q, elapsed, cfg, seed)


def run_blackjack_sarsa(cfg, seeds):
    env_factory = lambda: BlackjackWrapper(gym.make("Blackjack-v1"))
    temp_env = env_factory()
    n_states = len(temp_env.P)
    temp_env.close()
    results = []

    for seed in seeds:
        print(f"  SARSA Blackjack seed={seed} ...", end=" ", flush=True)
        r = _run_sarsa_single(env_factory, n_states, 2, cfg, seed)
        print(f"done ({r.wall_time:.1f}s)")
        results.append(r)
    return MultiSeedResult("SARSA", "Blackjack-v1", results, cfg)


def run_blackjack_qlearning(cfg, seeds):
    env_factory = lambda: BlackjackWrapper(gym.make("Blackjack-v1"))
    temp_env = env_factory()
    n_states = len(temp_env.P)
    temp_env.close()
    results = []

    for seed in seeds:
        print(f"  Q-Learning Blackjack seed={seed} ...", end=" ", flush=True)
        r = _run_qlearning_single(env_factory, n_states, 2, cfg, seed)
        print(f"done ({r.wall_time:.1f}s)")
        results.append(r)
    return MultiSeedResult("Q-Learning", "Blackjack-v1", results, cfg)


def run_cartpole_sarsa(cfg, seeds):
    discretizer = build_discretizer(CARTPOLE_BINS[cfg["bins_preset"]], CARTPOLE_CLAMPS)
    factory_cls = lambda: DiscretizedCartPole(discretizer)
    results = []

    for seed in seeds:
        print(f"  SARSA CartPole seed={seed} ...", end=" ", flush=True)
        r = _run_sarsa_single(factory_cls, discretizer.n_states, 2, cfg, seed)
        r.env_name = f"CartPole-v1[{discretizer.bins}]"
        r.algorithm = "SARSA"
        print(f"done ({r.wall_time:.1f}s)")
        results.append(r)

    return MultiSeedResult("SARSA", f"CartPole-v1[{discretizer.bins}]", results, cfg)


def run_cartpole_qlearning(cfg, seeds):
    discretizer = build_discretizer(CARTPOLE_BINS[cfg["bins_preset"]], CARTPOLE_CLAMPS)
    factory_cls = lambda: DiscretizedCartPole(discretizer)
    results = []

    for seed in seeds:
        print(f"  Q-Learning CartPole seed={seed} ...", end=" ", flush=True)
        r = _run_qlearning_single(factory_cls, discretizer.n_states, 2, cfg, seed)
        r.env_name = f"CartPole-v1[{discretizer.bins}]"
        r.algorithm = "Q-Learning"
        print(f"done ({r.wall_time:.1f}s)")
        results.append(r)

    return MultiSeedResult("Q-Learning", f"CartPole-v1[{discretizer.bins}]", results, cfg)