import numpy as np
import random
import torch

def set_global_seed(seed: int):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def linear_decay(step, init_val, min_val, decay_steps):
    frac = min(step / decay_steps, 1.0)
    return init_val + frac * (min_val - init_val)


def epsilon_greedy(Q_row, epsilon):
    if np.random.random() < epsilon:
        return np.random.randint(len(Q_row))
    else:
        return int(np.argmax(Q_row))

def aggregate_runs(curves_list, percentiles=(25, 75)):
    max_len = max(len(curves) for curves in curves_list)
    padded = np.array([np.pad(c, (0, max_len - len(c)), mode="edge") for c in curves_list])
    
    mean  = np.mean(padded, axis=0)
    lower = np.percentile(padded, percentiles[0], axis=0)
    upper = np.percentile(padded, percentiles[1], axis=0)
    return mean, lower, upper