import numpy as np


class CartPoleDiscretizer:
    def __init__(self, bins=None, clamps=None):
        self.bins = tuple(bins)
        self.clamps = clamps
        self.n_states = int(np.prod(self.bins))
        self.n_features = len(bins)

        self.edges = []
        for n_bins, (lo, hi) in zip(self.bins, self.clamps):
            self.edges.append(np.linspace(lo, hi, n_bins + 1))

        self._multipliers = np.ones(self.n_features, dtype=int)
        for i in range(self.n_features - 2, -1, -1):
            self._multipliers[i] = self._multipliers[i + 1] * self.bins[i + 1]


    def discretize(self, obs, f_batch=False):
        obs = np.asarray(obs, dtype=float)
        result = np.zeros(len(obs), dtype=int)
        idx = 0

        if f_batch:
            for i, (edges, mult) in enumerate(zip(self.edges, self._multipliers)):
                vals = np.clip(obs[:, i], edges[0], edges[-1])
                bin_i = np.searchsorted(edges[1:-1], vals)
                result += bin_i * mult
            return result
        else:
            for _, (val, edges, mult) in enumerate(zip(obs, self.edges, self._multipliers)):
                val = np.clip(val, edges[0], edges[-1])
                bin_i = np.searchsorted(edges[1:-1], val)
                idx += bin_i * mult
            return int(idx)


    def bin_edges_report(self):
        names = ["cart_pos", "cart_vel", "pole_angle", "pole_ang_vel"]
        lines = [f"Discretization: bins={self.bins}  n_states={self.n_states}"]
        for name, edges in zip(names, self.edges):
            lines.append(f"  {name}: {np.round(edges, 4).tolist()}")
        return "\n".join(lines)


def build_discretizer(cartpole_bins, clamps):
    return CartPoleDiscretizer(bins=cartpole_bins, clamps=clamps)