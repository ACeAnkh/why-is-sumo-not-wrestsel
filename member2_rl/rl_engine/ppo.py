"""PPO with one shared per-junction encoder (PLAN_RL.md Plan B).

Every junction is encoded by the same MLP and selects among its own green phases, so the
number of junctions is not baked into the weights: a 2x2 policy runs on 4x4 unchanged (H5).
The value head sees the mean junction embedding, which keeps the critic junction-count free too.
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn


class ActorCritic(nn.Module):
    def __init__(self, n_feat, n_act, hidden=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_feat, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, n_act)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x):                       # x: (B, J, F)
        h = self.enc(x)                         # (B, J, H)
        return self.pi(h), self.v(h.mean(1)).squeeze(-1)


class PPO:
    def __init__(self, n_feat, n_act, seed=0, lr=3e-4, gamma=0.99, lam=0.95, clip=0.2, ent=0.01,
                 epochs=4, batch=64, hidden=64, device="cpu"):
        torch.manual_seed(seed)
        self.net = ActorCritic(n_feat, n_act, hidden).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma, self.lam, self.clip, self.ent = gamma, lam, clip, ent
        self.epochs, self.batch, self.device = epochs, batch, device

    @torch.no_grad()
    def act(self, obs, greedy=False):
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)
        if x.dim() == 2:                      # (junctions, features) -> one batch entry
            x = x.unsqueeze(0)
        logits, value = self.net(x)
        dist = torch.distributions.Categorical(logits=logits[0])          # (J, A)
        a = dist.probs.argmax(-1) if greedy else dist.sample()
        return a.cpu().numpy(), float(dist.log_prob(a).sum()), float(value[0])

    def update(self, obs, act, logp, rew, done, val):
        """obs (T,J,F) act (T,J) logp (T,) rew (T,) done (T,) val (T,) -> dict of losses."""
        adv = np.zeros_like(rew)
        last = 0.0
        for t in range(len(rew) - 1, -1, -1):
            nonterm = 0.0 if done[t] else 1.0
            nxt = last if t == len(rew) - 1 else val[t + 1]
            last = adv[t] = rew[t] + self.gamma * nxt * nonterm - val[t]
        ret = adv + np.asarray(val)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        a = torch.as_tensor(act, dtype=torch.long, device=self.device)
        lp_old = torch.as_tensor(logp, dtype=torch.float32, device=self.device)
        ad = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        rt = torch.as_tensor(ret, dtype=torch.float32, device=self.device)
        n = len(rew)
        stats = {"pi": 0.0, "v": 0.0, "ent": 0.0, "kl": 0.0}
        for _ in range(self.epochs):
            idx = torch.randperm(n)
            for i in range(0, n, self.batch):
                b = idx[i:i + self.batch]
                logits, v = self.net(o[b])
                dist = torch.distributions.Categorical(logits=logits)
                lp = dist.log_prob(a[b]).sum(-1)                 # joint log-prob over junctions
                ratio = (lp - lp_old[b]).exp()
                s1 = ratio * ad[b]
                s2 = ratio.clamp(1 - self.clip, 1 + self.clip) * ad[b]
                pi_loss = -torch.min(s1, s2).mean()
                v_loss = ((v - rt[b]) ** 2).mean()
                ent = dist.entropy().sum(-1).mean()
                loss = pi_loss + 0.5 * v_loss - self.ent * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()
                stats["pi"] += float(pi_loss.detach()) / max(1, n // self.batch)
                stats["v"] += float(v_loss.detach()) / max(1, n // self.batch)
                stats["ent"] += float(ent.detach()) / max(1, n // self.batch)
                with torch.no_grad():
                    stats["kl"] += float((lp_old[b] - lp).mean()) / max(1, n // self.batch)
        return stats

    # ---------------------------------------------------------------- persistence
    def save(self, path, meta=None):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"state": self.net.state_dict(), "meta": meta or {}}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        m = ck["meta"]
        p = cls(m["n_feat"], m["n_act"], hidden=m.get("hidden", 64), device=device)
        p.net.load_state_dict(ck["state"])
        p.net.eval()
        return p, m

    def export_onnx(self, path, n_feat):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        dummy = torch.zeros(1, 1, n_feat)
        torch.onnx.export(self.net, dummy, path, input_names=["obs"], output_names=["logits", "value"],
                          dynamic_axes={"obs": {1: "junctions"}}, opset_version=17, dynamo=False)


class PolicyCallable:
    """I-3 policy object: act(features) -> green-phase index, meta dict, greedy."""

    def __init__(self, ppo, green_counts, meta):
        self.ppo, self.meta = ppo, meta
        self.n_act = max(green_counts)

    def act(self, features):
        a, _, _ = self.ppo.act(np.asarray(features, dtype=np.float32).reshape(1, -1), greedy=True)
        return int(a[0])

    def logits(self, features):
        import torch
        with torch.no_grad():
            lg, _ = self.ppo.net(torch.as_tensor(features, dtype=torch.float32).unsqueeze(0))
        return lg[0].numpy()

    @staticmethod
    def feature_order():
        from shield.sensing import FEATURE_ORDER
        return list(FEATURE_ORDER)
