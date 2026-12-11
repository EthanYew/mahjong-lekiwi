"""Give a trained teacher a new observation without starting over: a zero-weighted input inserted into a checkpoint.

    python -m sim_twin.rl.widen IN.pt OUT.pt --at 18 [--count 1]

Inserts `count` inputs at index `at` into the actor's and the critic's first layer, their observation normalisers
(mean 0, variance 1) and the optimiser's moments. The widened networks act exactly as before until training gives the
new inputs weight. Both groups start with the policy's observation, so the index is the same in each. Runs in either
env (torch only).
"""
import argparse

import torch


def _insert(t, at, count, dim, value=0.0):
    shape = list(t.shape)
    shape[dim] = count
    return torch.cat([t.narrow(dim, 0, at), torch.full(shape, value, dtype=t.dtype, device=t.device),
                      t.narrow(dim, at, t.shape[dim] - at)], dim)


def widen(checkpoint: dict, at: int, count: int = 1) -> dict:
    out = dict(checkpoint)
    first = {}
    for net in ("actor_state_dict", "critic_state_dict"):
        sd = dict(checkpoint[net])
        first[net] = sd["mlp.0.weight"]
        sd["mlp.0.weight"] = _insert(sd["mlp.0.weight"], at, count, 1)
        sd["obs_normalizer._mean"] = _insert(sd["obs_normalizer._mean"], at, count, 1, 0.0)
        sd["obs_normalizer._var"] = _insert(sd["obs_normalizer._var"], at, count, 1, 1.0)
        sd["obs_normalizer._std"] = _insert(sd["obs_normalizer._std"], at, count, 1, 1.0)
        out[net] = sd
    opt = checkpoint.get("optimizer_state_dict")
    if opt is not None:
        state = {}
        for i, s in opt["state"].items():
            s = dict(s)
            # the first layers' moments are the ones shaped like them (the optimiser holds the actor's, then the critic's)
            if any(s["exp_avg"].shape == w.shape for w in first.values()):
                for k in ("exp_avg", "exp_avg_sq"):
                    s[k] = _insert(s[k], at, count, 1)
            state[i] = s
        out["optimizer_state_dict"] = {**opt, "state": state}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--at", type=int, required=True)
    p.add_argument("--count", type=int, default=1)
    a = p.parse_args()
    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    torch.save(widen(ck, a.at, a.count), a.dst)
    print(f"{a.src} -> {a.dst}: {a.count} input(s) at {a.at}; actor "
          f"{tuple(ck['actor_state_dict']['mlp.0.weight'].shape)} -> "
          f"{tuple(torch.load(a.dst, weights_only=False)['actor_state_dict']['mlp.0.weight'].shape)}")


if __name__ == "__main__":
    main()
