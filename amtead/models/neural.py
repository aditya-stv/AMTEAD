"""Neural one-class detectors with seeding, early stopping and state_dict persistence.

* ContractiveAE  - MLP autoencoder with a true contractive penalty: an unbiased Hutchinson estimate of
                   ||J_f(x)||_F^2 (one extra backward pass). lam=0 gives a plain autoencoder.
* DeepSVDD       - bias-free, no BatchNorm, centre from an autoencoder-pretrained encoder, centre
                   coordinates pushed away from 0 (Ruff et al., 2018). Guards against collapse.
* DeepSAD        - DeepSVDD + a few labelled anomalies pushed away from the centre (Ruff et al., 2020).
                   Semi-supervised: reported separately.
* SeqAE          - 1-D convolutional autoencoder on raw (per-host scaled) windows.
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(min(4, torch.get_num_threads()))


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _split(X, frac=0.15, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    k = max(1, int(frac * len(X)))
    return X[idx[k:]], X[idx[:k]]


def _mlp(dims, bias=True, act=nn.ReLU, norm=True, last_act=False):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1], bias=bias))
        if i < len(dims) - 2 or last_act:
            if norm:
                layers.append(nn.LayerNorm(dims[i + 1], elementwise_affine=bias))
            layers.append(act())
    return nn.Sequential(*layers)


class _Base:
    def __init__(self, epochs=60, batch=256, lr=2e-3, wd=1e-5, patience=8, seed=0):
        self.epochs, self.batch, self.lr, self.wd, self.patience, self.seed = epochs, batch, lr, wd, patience, seed
        self.history = []

    def _loop(self, params, train_step, val_loss, Xtr, Xva):
        opt = torch.optim.Adam(params, lr=self.lr, weight_decay=self.wd)
        best, best_state, bad = np.inf, None, 0
        Xtr_t = torch.as_tensor(Xtr, dtype=torch.float32)
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(self.epochs):
            self._train(True)
            perm = torch.randperm(len(Xtr_t), generator=g)
            tl = 0.0
            for i in range(0, len(perm), self.batch):
                xb = Xtr_t[perm[i:i + self.batch]]
                opt.zero_grad()
                loss = train_step(xb)
                loss.backward()
                opt.step()
                tl += loss.item() * len(xb)
            self._train(False)
            with torch.no_grad():
                vl = val_loss(torch.as_tensor(Xva, dtype=torch.float32)).item()
            self.history.append((tl / len(Xtr_t), vl))
            if vl < best - 1e-6:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in self._state().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self._load(best_state)
        self._train(False)
        return self


class ContractiveAE(_Base):
    def __init__(self, dims=(64, 32, 8), lam=1e-3, **kw):
        super().__init__(**kw)
        self.dims, self.lam = dims, lam

    def _train(self, on):
        self.enc.train(on); self.dec.train(on)

    def _state(self):
        return {**{"e." + k: v for k, v in self.enc.state_dict().items()},
                **{"d." + k: v for k, v in self.dec.state_dict().items()}}

    def _load(self, s):
        self.enc.load_state_dict({k[2:]: v for k, v in s.items() if k.startswith("e.")})
        self.dec.load_state_dict({k[2:]: v for k, v in s.items() if k.startswith("d.")})

    def fit(self, X):
        seed_all(self.seed)
        d = X.shape[1]
        self.enc = _mlp((d, *self.dims))
        self.dec = _mlp((self.dims[-1], *self.dims[-2::-1], d))
        Xtr, Xva = _split(X, seed=self.seed)

        def step(x):
            if self.lam > 0:
                x = x.clone().requires_grad_(True)
                z = self.enc(x)
                v = torch.randn_like(z)
                (jtv,) = torch.autograd.grad(z, x, grad_outputs=v, create_graph=True)
                pen = jtv.pow(2).sum(1).mean()
            else:
                z, pen = self.enc(x), torch.zeros(())
            return F.mse_loss(self.dec(z), x) + self.lam * pen

        return self._loop(list(self.enc.parameters()) + list(self.dec.parameters()), step,
                          lambda x: F.mse_loss(self.dec(self.enc(x)), x), Xtr, Xva)

    def score(self, X):
        with torch.no_grad():
            x = torch.as_tensor(X, dtype=torch.float32)
            return ((self.dec(self.enc(x)) - x) ** 2).mean(1).numpy()

    def feature_errors(self, X):
        with torch.no_grad():
            x = torch.as_tensor(X, dtype=torch.float32)
            return ((self.dec(self.enc(x)) - x) ** 2).numpy()


class DeepSVDD(_Base):
    """Bias-free encoder (no affine norm) so the trivial constant map is not reachable."""

    def __init__(self, dims=(64, 32, 16), pretrain_epochs=20, **kw):
        super().__init__(**kw)
        self.dims, self.pretrain_epochs = dims, pretrain_epochs

    def _train(self, on):
        self.net.train(on)

    def _state(self):
        return self.net.state_dict()

    def _load(self, s):
        self.net.load_state_dict(s)

    def _build(self, d):
        self.net = _mlp((d, *self.dims), bias=False, act=nn.LeakyReLU, norm=False)

    def _pretrain(self, X):
        d = X.shape[1]
        dec = _mlp((self.dims[-1], *self.dims[-2::-1], d), bias=False, act=nn.LeakyReLU, norm=False)
        opt = torch.optim.Adam(list(self.net.parameters()) + list(dec.parameters()), lr=self.lr)
        Xt = torch.as_tensor(X, dtype=torch.float32)
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.pretrain_epochs):
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(perm), self.batch):
                xb = Xt[perm[i:i + self.batch]]
                opt.zero_grad()
                F.mse_loss(dec(self.net(xb)), xb).backward()
                opt.step()

    def _init_center(self, X, eps=0.1):
        with torch.no_grad():
            c = self.net(torch.as_tensor(X, dtype=torch.float32)).mean(0)
        c[(c.abs() < eps) & (c < 0)] = -eps
        c[(c.abs() < eps) & (c >= 0)] = eps
        self.c = c

    def fit(self, X, Xa=None):
        seed_all(self.seed)
        self._build(X.shape[1])
        self._pretrain(X)
        self._init_center(X)
        Xtr, Xva = _split(X, seed=self.seed)
        dist = lambda x: ((self.net(x) - self.c) ** 2).sum(1)
        return self._loop(self.net.parameters(), lambda x: dist(x).mean(), lambda x: dist(x).mean(), Xtr, Xva)

    def score(self, X):
        with torch.no_grad():
            return ((self.net(torch.as_tensor(X, dtype=torch.float32)) - self.c) ** 2).sum(1).numpy()


class DeepSAD(DeepSVDD):
    """Semi-supervised: labelled anomalies Xa are pushed away (inverse distance), eta weights them."""

    def __init__(self, eta=1.0, **kw):
        super().__init__(**kw)
        self.eta = eta

    def fit(self, X, Xa=None):
        seed_all(self.seed)
        self._build(X.shape[1])
        self._pretrain(X)
        self._init_center(X)
        Xtr, Xva = _split(X, seed=self.seed)
        Xa_t = torch.as_tensor(Xa, dtype=torch.float32) if Xa is not None and len(Xa) else None
        g = torch.Generator().manual_seed(self.seed + 1)
        dist = lambda x: ((self.net(x) - self.c) ** 2).sum(1)

        def step(x):
            loss = dist(x).mean()
            if Xa_t is not None:
                idx = torch.randint(0, len(Xa_t), (max(8, len(x) // 4),), generator=g)
                loss = loss + self.eta * (1.0 / (dist(Xa_t[idx]) + 1e-6)).mean()
            return loss

        return self._loop(self.net.parameters(), step, lambda x: dist(x).mean(), Xtr, Xva)


class SeqAE(_Base):
    """Conv1d autoencoder on raw windows (n, L, 3)."""

    def __init__(self, ch=16, latent=8, **kw):
        super().__init__(**kw)
        self.ch, self.latent = ch, latent

    class _Net(nn.Module):
        def __init__(self, L, ch, latent):
            super().__init__()
            self.L = L
            self.enc = nn.Sequential(nn.Conv1d(3, ch, 5, padding=2), nn.ReLU(),
                                     nn.Conv1d(ch, ch, 5, padding=2, stride=2), nn.ReLU())
            Lh = (L + 1) // 2
            self.fc_e = nn.Linear(ch * Lh, latent)
            self.fc_d = nn.Linear(latent, ch * Lh)
            self.dec = nn.Sequential(nn.ConvTranspose1d(ch, ch, 5, stride=2, padding=2, output_padding=(L + 1) % 2),
                                     nn.ReLU(), nn.Conv1d(ch, 3, 5, padding=2))
            self.ch, self.Lh = ch, Lh

        def forward(self, x):                     # x: (n, L, 3)
            h = self.enc(x.transpose(1, 2))
            z = self.fc_e(h.flatten(1))
            h = self.fc_d(z).view(-1, self.ch, self.Lh)
            return self.dec(h)[:, :, :self.L].transpose(1, 2)

    def _train(self, on):
        self.net.train(on)

    def _state(self):
        return self.net.state_dict()

    def _load(self, s):
        self.net.load_state_dict(s)

    def fit(self, W):
        seed_all(self.seed)
        self.net = self._Net(W.shape[1], self.ch, self.latent)
        Wtr, Wva = _split(W, seed=self.seed)
        loss = lambda x: F.mse_loss(self.net(x), x)
        return self._loop(self.net.parameters(), loss, loss, Wtr, Wva)

    def score(self, W):
        with torch.no_grad():
            x = torch.as_tensor(W, dtype=torch.float32)
            return ((self.net(x) - x) ** 2).mean((1, 2)).numpy()


def n_params(model):
    mods = [getattr(model, a) for a in ("enc", "dec", "net") if hasattr(model, a)]
    return int(sum(p.numel() for m in mods for p in m.parameters()))
