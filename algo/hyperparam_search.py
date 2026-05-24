import gymnasium as gym
import numpy as np
import os
import time
import yaml

from bettermdptools.envs.blackjack_wrapper import BlackjackWrapper
from bettermdptools.algorithms.planner import Planner

from algo.dynamic_programming import model_to_dict, build_cartpole_model
from utils.helper import set_global_seed, linear_decay, epsilon_greedy
from utils.cartpole_discretize import build_discretizer


filepath = os.path.join(os.path.abspath(os.path.dirname(__file__)), '../config/config.yaml')
with open(filepath, 'r') as config_file:
    config = yaml.safe_load(config_file)

config['DYNAMIC_PROGRAMMING']["theta"] = float(config['DYNAMIC_PROGRAMMING']["theta"])
SEED = config['SEEDS'][0]
DP_CONFIG = config['DYNAMIC_PROGRAMMING']
CARTPOLE_BINS = {k: tuple(v) for k, v in config['CARTPOLE_BINS'].items()}
CARTPOLE_CLAMPS = [tuple(pair) for pair in config['CARTPOLE_CLAMPS']]
CARTPOLE_DEFAULT_BINS = 'fine'
SARSA_CONFIG = config['SARSA_HYPERPARAMS']
QLEARNING_CONFIG = config['QLEARNING_HYPERPARAMS']

class SearchResult:
    def __init__(self, method: str, env_name: str, best_cfg: dict,
                 search_log: list, wall_time: float):
        self.method     = method
        self.env_name   = env_name
        self.best_cfg   = best_cfg
        self.search_log = search_log
        self.wall_time  = wall_time

    def best_score(self):
        return max(e["score"] for e in self.search_log)


def _cfg_str(config):
    skip = {"_budget", "alpha_decay", "n_episodes", "max_steps", "epsilon_init", "alpha_min"}
    parts = []

    for k, v in config.items():
        if k in skip:
            continue
        parts.append(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}")

    return "  ".join(parts[:5])


def _stage_search(stage,log, score_fn, candidates, episode, seed, n1):
    scored = []
    for i, cfg in enumerate(candidates):
        cfg["_budget"] = episode
        sc = score_fn(cfg, seed)
        scored.append((sc, cfg))
        log.append({"stage": stage, "cfg": cfg, "score": sc})
        print(f"    [{i+1:02d}/{n1}] {_cfg_str(cfg)}  → {sc:.4f}")

    scored.sort(key=lambda x: -x[0])
    return log, scored


def _search(score_fn, sample_fn, refine_fn, base_cfg, n1, ep1, keep1, ep2, seed, label):
    rng = np.random.default_rng(seed)
    log = []

    print(f"\n  [Stage 1] {label}  N={n1}  pilot={ep1} eps")
    candidates = [sample_fn(rng, base_cfg) for _ in range(n1)]
    log, scored1 = _stage_search(1, log, score_fn, candidates, ep1, seed, n1)
    top1 = [c for _, c in scored1[:keep1]]

    print(f"\n  [Stage 2] top-{keep1} → budget={ep2}")
    log, scored2 = _stage_search(2, log, score_fn, top1, ep2, seed, keep1)
    champion = scored2[0][1]

    print(f"\n  [Stage 3] local refinement  champion: {_cfg_str(champion)}")
    neighbours = refine_fn(champion)
    log, scored3 = _stage_search(3, log, score_fn, neighbours, ep2, seed, keep1)
    best = scored3[0][1]
    print(f"\n  ✓ Winner: {_cfg_str(best)}  score={scored3[0][0]:.4f}")
    return best, log


def _eval_dp_blackjack(algorithm, cfg, seed):
    set_global_seed(seed)
    env = gym.make("Blackjack-v1")
    env = BlackjackWrapper(env)
    planner = Planner(env.P)

    if algorithm == "VI":
        V, V_track, _ = planner.value_iteration(
            gamma=cfg["gamma"], n_iters=3000, theta=cfg["theta"])
    else:
        V, V_track, _ = planner.policy_iteration(
            gamma=cfg["gamma"], n_iters=3000, theta=cfg["theta"])
    env.close()

    n_iters = len(V_track) - 1
    return float(np.mean(np.abs(V))) - n_iters / 2000.0


def _sample_dp(rng, base_cfg):
    cfg = dict(base_cfg)
    cfg["gamma"] = float(rng.uniform(0.80, 0.9999))
    cfg["theta"] = float(10 ** rng.uniform(-10, -4))
    return cfg


def _refine_dp(champion):
    neighbours = []
    for gm in [champion["gamma"] * m for m in (0.98, 1.0, 1.01)]:
        for tm in (0.1, 1.0, 10.0):
            cfg = dict(champion)
            cfg["gamma"] = float(np.clip(gm, 0.5, 0.9999))
            cfg["theta"] = float(np.clip(champion["theta"] * tm, 1e-12, 1e-2))
            neighbours.append(cfg)
    return neighbours


def _eval_dp_cartpole(algorithm, cfg, seed):
    set_global_seed(seed)
    preset   = cfg.get("bins_preset", CARTPOLE_DEFAULT_BINS)
    disc     = build_discretizer(CARTPOLE_BINS[preset], CARTPOLE_CLAMPS)
    n_model  = max(500, cfg.get("_budget", 200) * 5)

    P, R    = build_cartpole_model(disc, n_episodes=n_model, seed=seed)
    P_dict  = model_to_dict(P, R, disc.n_states, 2)
    planner = Planner(P_dict)

    if algorithm == "VI":
        V, V_track, _ = planner.value_iteration(
            gamma=cfg["gamma"], n_iters=2000, theta=cfg["theta"])
    else:
        V, V_track, _ = planner.policy_iteration(
            gamma=cfg["gamma"], n_iters=2000, theta=cfg["theta"])

    n_iters = len(V_track) - 1
    return float(np.mean(np.abs(V))) - n_iters / 1000.0


def _sample_dp_cartpole(rng, base_cfg):
    cfg = _sample_dp(rng, base_cfg)
    cfg["bins_preset"] = str(rng.choice(list(CARTPOLE_BINS.keys())))
    return cfg


def _get_alpha_eps(step, cfg, n_ep, type):
    if(type == "alpha"):
        return linear_decay(step, cfg.get("epsilon_init", 1.0),
                            cfg.get("epsilon_min", 0.01), n_ep)
    else:
        return linear_decay(step, cfg.get("epsilon_init", 1.0),
                        cfg.get("epsilon_min", 0.01), cfg.get("epsilon_decay", 10_000))


def _eval_rl_blackjack(algorithm, cfg, seed):
    set_global_seed(seed)
    n_ep = cfg.get("_budget", 200)

    env = gym.make("Blackjack-v1")
    env = BlackjackWrapper(env)
    n_states = len(env.P)
    Q = np.zeros((n_states, 2))
    results, total_steps = [], 0

    for ep in range(n_ep):
        obs, _ = env.reset()
        s = obs if isinstance(obs, int) else obs
        ep_r = 0.0

        if algorithm == "SARSA":
            a = epsilon_greedy(Q[s], _get_alpha_eps(total_steps, cfg, n_ep, "epsilon"))

        for _ in range(cfg.get("max_steps", 200)):
            if algorithm == "Q-Learning":
                a = epsilon_greedy(Q[s], _get_alpha_eps(total_steps, cfg, n_ep, "epsilon"))

            obs2, r, terminated, truncated, _ = env.step(a)
            s2 = obs2 if isinstance(obs2, int) else obs2
            done = terminated or truncated
            ep_r += r
            total_steps += 1
            alpha = _get_alpha_eps(total_steps, cfg, n_ep, "alpha")

            if algorithm == "SARSA":
                a2 = epsilon_greedy(Q[s2], _get_alpha_eps(total_steps, cfg, n_ep, "epsilon"))
                Q[s, a] += alpha * (r + cfg["gamma"] * Q[s2, a2] * (not done) - Q[s, a])
                s, a = s2, a2
            else:
                Q[s, a] += alpha * (r + cfg["gamma"] * np.max(Q[s2]) * (not done) - Q[s, a])
                s = s2
            if done:
                break
        results.append(ep_r)
    env.close()
    window = max(1, n_ep // 5)
    return float(np.mean(results[-window:]))


def _sample_rl(rng, base_cfg):
    cfg = dict(base_cfg)
    cfg["alpha_init"]    = float(10 ** rng.uniform(-2, 0))
    cfg["alpha_min"]     = cfg["alpha_init"] * float(rng.uniform(0.05, 0.3))
    cfg["epsilon_decay"] = int(rng.integers(2_000, 25_000))
    cfg["gamma"]         = float(rng.uniform(0.90, 0.999))
    return cfg


def _refine_rl(champion):
    neighbours = []
    for am in (0.5, 1.0, 2.0):
        for dm in (0.75, 1.0, 1.25):
            cfg = dict(champion)
            cfg["alpha_init"] = float(np.clip(champion["alpha_init"] * am, 0.005, 1.0))
            cfg["alpha_min"] = cfg["alpha_init"] * 0.2
            cfg["epsilon_decay"] = int(champion["epsilon_decay"] * dm)
            neighbours.append(cfg)
    return neighbours


def _eval_rl_cartpole(algorithm, cfg, seed):
    set_global_seed(seed)
    n_ep   = cfg.get("_budget", 200)
    preset = cfg.get("bins_preset", CARTPOLE_DEFAULT_BINS)
    disc   = build_discretizer(CARTPOLE_BINS[preset], CARTPOLE_CLAMPS)
    env = gym.make("CartPole-v1")
    Q   = np.zeros((disc.n_states, 2))
    results, total_steps = [], 0

    for ep in range(n_ep):
        obs, _ = env.reset(seed=seed + ep)
        s = disc.discretize(obs)
        ep_r = 0.0

        if algorithm == "SARSA":
            a = epsilon_greedy(Q[s], _get_alpha_eps(total_steps, cfg, n_ep, "epsilon"))

        for _ in range(cfg.get("max_steps", 500)):
            if algorithm == "Q-Learning":
                a = epsilon_greedy(Q[s], _get_alpha_eps(total_steps, cfg, n_ep, "epsilon"))
            
            obs2, r, terminated, truncated, _ = env.step(a)
            s2   = disc.discretize(obs2)
            done = terminated or truncated
            ep_r += r
            total_steps += 1
            alpha = _get_alpha_eps(total_steps, cfg, n_ep, "alpha")
            
            if algorithm == "SARSA":
                a2 = epsilon_greedy(Q[s2], _get_alpha_eps(total_steps, cfg, n_ep, "epsilon"))
                Q[s, a] += alpha * (r + cfg["gamma"] * Q[s2, a2] * (not done) - Q[s, a])
                s, a = s2, a2
            else:
                Q[s, a] += alpha * (r + cfg["gamma"] * np.max(Q[s2]) * (not done) - Q[s, a])
                s = s2
            if done:
                break

        results.append(ep_r)
    env.close()
    window = max(1, n_ep // 5)
    return float(np.mean(results[-window:]))


def _sample_rl_cartpole(rng, base_cfg):
    cfg = _sample_rl(rng, base_cfg)
    cfg["bins_preset"] = str(rng.choice(["medium", "fine", "finest"]))
    return cfg


def search_vipi_blackjack(method, label):
    t0 = time.perf_counter()
    best, log = _search(
        score_fn=lambda cfg, s: _eval_dp_blackjack(method, cfg, s),
        sample_fn=_sample_dp, refine_fn=_refine_dp, base_cfg=DP_CONFIG,
        n1=24, ep1=100, keep1=8, ep2=200, seed=SEED, label=label
    )
    
    best_clean = {k: v for k, v in best.items() if not k.startswith("_")}
    return SearchResult(method, "Blackjack-v1", best_clean, log, time.perf_counter() - t0)


def search_vipi_cartpole(method, label):
    t0 = time.perf_counter()
    best, log = _search(
        score_fn=lambda cfg, s: _eval_dp_cartpole(method, cfg, s),
        sample_fn=_sample_dp_cartpole, refine_fn=_refine_dp, base_cfg=DP_CONFIG,
        n1=16, ep1=150, keep1=6, ep2=300, seed=SEED, label=label
    )
    
    best_clean = {k: v for k, v in best.items() if not k.startswith("_")}
    return SearchResult(method, "CartPole-v1", best_clean, log, time.perf_counter() - t0)


def search_sarsa_qlearning_blackjack(method, label, config):
    t0 = time.perf_counter()
    best, log = _search(
        score_fn=lambda cfg, s: _eval_rl_blackjack(method, cfg, s),
        sample_fn=_sample_rl, refine_fn=_refine_rl, base_cfg=config,
        n1=24, ep1=200, keep1=8, ep2=500, seed=SEED, label=label
    )

    best_clean = {k: v for k, v in best.items() if not k.startswith("_")}
    return SearchResult(method, "Blackjack-v1", best_clean, log, time.perf_counter() - t0)


def search_sarsa_qlearning_cartpole(method, label, config):
    t0 = time.perf_counter()
    best, log = _search(
        score_fn=lambda cfg, s: _eval_rl_cartpole(method, cfg, s),
        sample_fn=_sample_rl_cartpole, refine_fn=_refine_rl, base_cfg=config,
        n1=24, ep1=300, keep1=8, ep2=700, seed=SEED, label=label
    )

    best_clean = {k: v for k, v in best.items() if not k.startswith("_")}
    return SearchResult(method, "CartPole-v1", best_clean, log, time.perf_counter() - t0)


def search_hyperparam_blackjack():
    results = {}
    print("\nSearching hyperparameters for Blackjack - VI...")
    results["vi_blackjack"] = search_vipi_blackjack("VI", "VI/Blackjack")
    print("\nSearching hyperparameters for Blackjack - PI...")
    results["pi_blackjack"] = search_vipi_blackjack("PI", "PI/Blackjack")

    print("\nSearching hyperparameters for Blackjack - SARSA...")
    results["sarsa_blackjack"] = search_sarsa_qlearning_blackjack("SARSA", "SARSA/Blackjack", SARSA_CONFIG)
    print("\nSearching hyperparameters for Blackjack - Q-Learning...")
    results["ql_blackjack"] = search_sarsa_qlearning_blackjack("Q-Learning", "Q-Learning/Blackjack", QLEARNING_CONFIG)
    return results


def search_hyperparam_cartpole():
    results = {}
    print("\nSearching hyperparameters for CartPole - VI...")
    results["vi_cartpole"] = search_vipi_cartpole("VI", "VI/CartPole")
    print("\nSearching hyperparameters for CartPole - PI...")
    results["pi_cartpole"] = search_vipi_cartpole("PI", "PI/CartPole")

    print("\nSearching hyperparameters for CartPole - SARSA...")
    results["sarsa_cartpole"] = search_sarsa_qlearning_cartpole("SARSA", "SARSA/CartPole", SARSA_CONFIG)
    print("\nSearching hyperparameters for CartPole - Q-Learning...")
    results["ql_cartpole"] = search_sarsa_qlearning_cartpole("Q-Learning", "Q-Learning/CartPole", QLEARNING_CONFIG)
    return results
