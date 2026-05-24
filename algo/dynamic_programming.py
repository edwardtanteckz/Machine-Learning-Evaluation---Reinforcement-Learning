import gymnasium as gym
import numpy as np
import time

from bettermdptools.envs.blackjack_wrapper import BlackjackWrapper
from bettermdptools.algorithms.planner import Planner

from utils.helper import set_global_seed
from utils.cartpole_discretize import build_discretizer

class DPResult:
    def __init__(self, algorithm, env_name, V, policy, n_iters, wall_time,
                 delta_history=None, gamma=None):
        self.algorithm    = algorithm
        self.env_name     = env_name
        self.V            = V
        self.policy       = policy
        self.n_iters      = n_iters
        self.wall_time    = wall_time
        self.delta_history = delta_history or []
        self.gamma        = gamma

    def print_summary(self):
        print(f"\n{'─'*40}")
        print(f"  {self.algorithm} on {self.env_name}")
        print(f"{'─'*40}")

        print(f"  Iterations    : {self.n_iters}")
        print(f"  Wall-clock    : {self.wall_time:.4f}s")
        print(f"  Mean |V|      : {np.mean(np.abs(self.V)):.4f}")
        print(f"  Max |V|       : {np.max(np.abs(self.V)):.4f}")
        if len(self.delta_history) > 0:
            print(f"  Final ΔV      : {self.delta_history[-1]:.2e}")


def model_to_dict(P, R, n_states, n_actions):
    P_dict = {}

    for s in range(n_states):
        P_dict[s] = {}
        for a in range(n_actions):
            transitions = []
            for s2 in range(n_states):
                prob = P[a, s, s2]
                if prob > 0:
                    r = R[s, a]
                    done = ((R[s, a] == 0) and (P[a, s, s].item() > 0.99))
                    transitions.append((prob, s2, r, done))

            if not transitions:
                transitions = [(1.0, s, 0.0, True)]
            P_dict[s][a] = transitions

    return P_dict


def build_cartpole_model(discretizer, n_episodes, seed):
    set_global_seed(seed)
    env = gym.make("CartPole-v1")
    env.reset(seed=seed)

    n_state = discretizer.n_states
    n_action = 2

    counts   = np.zeros((n_action, n_state, n_state), dtype=np.float64)
    rewards  = np.zeros((n_state, n_action), dtype=np.float64)
    r_counts = np.zeros((n_state, n_action), dtype=np.float64)

    for _ in range(n_episodes):
        obs, _ = env.reset()
        state = discretizer.discretize(obs)
        done = False

        while not done:
            action = env.action_space.sample()
            obs2, r, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state2 = discretizer.discretize(obs2)

            counts[action, state, state2] += 1
            rewards[state, action]    += r
            r_counts[state, action]   += 1
            state = state2
    env.close()

    P = np.zeros_like(counts)
    for a in range(n_action):
        row_sums = counts[a].sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        P[a] = counts[a] / row_sums

    R = np.zeros((n_state, n_action))
    mask = r_counts > 0
    R[mask] = rewards[mask] / r_counts[mask]

    return P, R


def run_blackjack_vipi(gamma, theta, seed, method):
    gamma = gamma
    theta = theta
    set_global_seed(seed)
    env = gym.make("Blackjack-v1")
    env = BlackjackWrapper(env)

    t0 = time.perf_counter()
    if(method == "Value Iteration"):
        V, V_track, pi = Planner(env.P).value_iteration(gamma=gamma, n_iters=10000, theta=theta)
    else:
        V, V_track, pi = Planner(env.P).policy_iteration(gamma=gamma, n_iters=10000, theta=theta)
    elapsed = time.perf_counter() - t0

    delta_history = [np.max(np.abs(V_track[i+1] - V_track[i])) for i in range(len(V_track)-1)]
    return DPResult(method, "Blackjack-v1", V, pi, len(V_track)-1, elapsed, delta_history, gamma)


def run_cartpole_vipi(bins_preset, gamma, theta, n_model_episodes, seed, clamps, cartpole_bins, method):
    set_global_seed(seed)
    disc = build_discretizer(cartpole_bins[bins_preset], clamps)

    print(f"  Building CartPole model: {bins_preset} bins {cartpole_bins[bins_preset]} "
          f"→ {disc.n_states} states ...")
    t0 = time.perf_counter()

    P, R = build_cartpole_model(disc, n_episodes=n_model_episodes, seed=seed)
    P_dict = model_to_dict(P, R, disc.n_states, 2)
    
    if(method == "Value Iteration"):
        V, V_track, pi = Planner(P_dict).value_iteration(gamma=gamma, n_iters=10000, theta=theta)
    else:
        V, V_track, pi = Planner(P_dict).policy_iteration(gamma=gamma, n_iters=10000, theta=theta)
    elapsed = time.perf_counter() - t0

    delta_history = [np.max(np.abs(V_track[i+1] - V_track[i]))
                     for i in range(len(V_track)-1)]

    result = DPResult(method, f"CartPole-v1[{bins_preset}]",
                      V, pi, len(V_track)-1, elapsed, delta_history, gamma)
    result.discretizer = disc
    return result