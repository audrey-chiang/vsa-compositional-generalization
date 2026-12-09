"""The encodings of the four-attribute experiment: how a (type, size, color, pos) label becomes a target, a loss and a
decoder for the network's output q.

MultAdditiveEncoding
    Hersche et al.'s fix (Supp. Note 1b, eq. 4): w = r_type t_a + r_size s_b + r_color c_c + r_pos l_d with random
    bipolar role vectors r_i and their nvsa codebooks (generate_IM). Each attribute is read out by unbinding with its
    role. Type and position use cosine + cross-entropy against their codebooks; size and color, which are ordered, use
    the hyperspherical (ordinal) head of OrdinalSlot.

RoleFillerEncoding
    w = sum_a r_a f_a with roles and fillers from common.codes.make_code (random vectors or a linear code). All
    attributes are categorical: unbind with r_a, cosine against the fillers of a, cross-entropy (or the L2 unbinding
    loss), argmax. With arc=True, size and color get OrdinalSlot heads instead (the ablation that isolates ordered
    fillers from everything else that differs between the two encodings).

Choices Hersche et al. did not specify are marked CHOICE.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nvsa.perception.metrics import generate_IM

from common.codes import CodeVectors, make_code
from common.raven import ATTRS, DIMS, SIZES


class OrdinalSlot(nn.Module):
    """Hyperspherical-prototype head for an ORDERED attribute (size, color).

    proto_loss="cosine" is what the paper describes. Hersche et al., Supp. Note 1b: "Instead of dictating the target
    vector of every attribute value, hyperspherical regression only defines the target vectors of the minimum and
    maximum values." So a single reference vector x is stored (the maximum; the minimum is -x), value i has the SCALAR
    target

        rho_i = 2 i / (m - 1) - 1                                        (their eq. 5)

    and the loss is the squared error between that scalar and the cosine of the unbound vector with x. This is eq. (7)
    of their ref. 57 (Mettes, van der Pol & Snoek, "Hyperspherical Prototype Networks", NeurIPS 2019):
    L_r = sum_i (rho_i - cos theta_{z_i, p_u})^2. Only the angle to x is constrained; every direction on that cone is
    equally correct. Decoding picks the value whose rho_i is nearest to cos(u, x).

    proto_loss="vector" is a STRICTER variant, used before the paper's form was checked and kept for comparison (runs
    tagged "-protovector"). It places m prototype vectors on one great circle through x and a random y orthogonal to x,
    and takes the squared distance from the unbound vector to the correct one. That fixes the whole direction rather
    than only the angle to x, so it gives more information per example. It is NOT what the paper describes.
    """

    def __init__(self, m: int, d: int, rng: np.random.Generator, proto_loss: str = "cosine"):
        super().__init__()
        if proto_loss not in ("cosine", "vector"):
            raise ValueError(f"proto_loss must be 'cosine' or 'vector', got {proto_loss!r}")
        self.m, self.proto_loss = m, proto_loss
        alpha = 2.0 * np.arange(m) / (m - 1) - 1.0
        x = rng.standard_normal(d)
        x /= np.linalg.norm(x)
        self.register_buffer("x", torch.from_numpy(x.astype(np.float32)))
        self.register_buffer("targets", torch.from_numpy(alpha.astype(np.float32)))
        if proto_loss == "vector":
            y = rng.standard_normal(d)
            y -= (y @ x) * x
            y /= np.linalg.norm(y)
            protos = alpha[:, None] * x[None, :] + np.sqrt(1.0 - alpha[:, None] ** 2) * y[None, :]
            self.register_buffer("protos", torch.from_numpy(protos.astype(np.float32)))

    def loss(self, u: torch.Tensor, target_idx: torch.Tensor) -> torch.Tensor:
        u = F.normalize(u, dim=1)
        if self.proto_loss == "cosine":
            return ((self.targets[target_idx] - u @ self.x) ** 2).mean()
        return ((u - self.protos[target_idx]) ** 2).sum(dim=1).mean()

    @torch.no_grad()
    def predict(self, u: torch.Tensor) -> torch.Tensor:
        u = F.normalize(u, dim=1)
        if self.proto_loss == "cosine":
            return (u @ self.x)[:, None].sub(self.targets[None, :]).abs().argmin(dim=1)
        return (u @ F.normalize(self.protos, dim=1).T).argmax(dim=1)


class MultAdditiveEncoding(nn.Module):
    def __init__(self, d: int, codebook_seed: int, s_init: float, proto_loss: str = "cosine"):
        super().__init__()
        rng = np.random.default_rng(codebook_seed)
        _, im_dict = generate_IM(d, dims=DIMS, rng=rng)
        roles = (rng.integers(0, 2, size=(4, d)) * 2 - 1).astype(np.float32)  # r_i in {-1,+1}^d
        self.register_buffer("roles", torch.from_numpy(roles))
        self.register_buffer("type_codes", im_dict[0, : DIMS[0]].clone())
        self.register_buffer("pos_codes", im_dict[3, : DIMS[3]].clone())
        self.size_slot = OrdinalSlot(DIMS[1], d, rng, proto_loss)
        self.color_slot = OrdinalSlot(DIMS[2], d, rng, proto_loss)
        # CHOICE: one trainable inverse temperature shared by the two classification slots.
        self.s = nn.Parameter(torch.tensor([s_init], dtype=torch.float32))

    def unbind(self, q: torch.Tensor, slot: int) -> torch.Tensor:
        return q * self.roles[slot]  # bipolar roles are self-inverse

    @staticmethod
    def _cos(u: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        return F.normalize(u, dim=1) @ F.normalize(codes, dim=1).T

    def loss(self, q: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        l_type = F.cross_entropy(self.s * self._cos(self.unbind(q, 0), self.type_codes), y[:, 0])
        l_pos = F.cross_entropy(self.s * self._cos(self.unbind(q, 3), self.pos_codes), y[:, 3])
        # Ordered attributes: see OrdinalSlot. CHOICE: all four terms weighted equally.
        l_size = self.size_slot.loss(self.unbind(q, 1), y[:, 1])
        l_color = self.color_slot.loss(self.unbind(q, 2), y[:, 2])
        return l_type + l_size + l_color + l_pos

    @torch.no_grad()
    def predict(self, q: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [
                self._cos(self.unbind(q, 0), self.type_codes).argmax(dim=1),
                self.size_slot.predict(self.unbind(q, 1)),
                self.color_slot.predict(self.unbind(q, 2)),
                self._cos(self.unbind(q, 3), self.pos_codes).argmax(dim=1),
            ],
            dim=1,
        )


class RoleFillerEncoding(nn.Module):
    """Target w = sum_a r_a f_a with roles and fillers from common.codes.make_code.

    slot_loss for the categorical slots:
        "ce"  softmax cross-entropy over s cos(u_a, f_a,j), s trainable (default)
        "l2"  the unbinding loss slot_lambda * ||q r_a - f_a,y||^2, unnormalised, summed over slots
    """

    def __init__(self, code: CodeVectors, s_init: float, arc: bool = False, arc_seed: int = 0,
                 proto_loss: str = "cosine", slot_loss: str = "ce", slot_lambda: float = 1.0):
        super().__init__()
        if slot_loss not in ("ce", "l2"):
            raise ValueError(f"slot_loss must be 'ce' or 'l2', got {slot_loss!r}")
        self.slot_loss, self.slot_lambda = slot_loss, slot_lambda
        self.d = code.d
        self.code_family = code.family
        self.code_diagnostics = code.diagnostics
        self.attrs = tuple(code.attrs)                                  # active attributes, in role order
        self.active_slots = tuple(ATTRS.index(a) for a in self.attrs)   # columns of the (N, 4) label tensor
        self.arc_attrs = tuple(a for a in ("size", "color") if a in self.attrs) if arc else ()
        rng = np.random.default_rng(arc_seed)
        self.register_buffer("roles", code.roles.clone())
        self.ordinal = nn.ModuleDict()
        for a in self.attrs:
            if a in self.arc_attrs:
                self.ordinal[a] = OrdinalSlot(SIZES[a], self.d, rng, proto_loss)
            else:
                self.register_buffer(f"fillers_{a}", code.fillers[a].clone())
        self.s = nn.Parameter(torch.tensor([s_init], dtype=torch.float32))

    def fillers(self, a: str) -> torch.Tensor:
        return getattr(self, f"fillers_{a}")

    def _unbound(self, q: torch.Tensor, i: int) -> torch.Tensor:
        return q * self.roles[i]

    def _scores(self, q: torch.Tensor, i: int, a: str) -> torch.Tensor:
        return F.normalize(self._unbound(q, i), dim=1) @ F.normalize(self.fillers(a), dim=1).T

    def loss(self, q: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        total = 0.0
        for i, a in enumerate(self.attrs):
            col = ATTRS.index(a)
            if a in self.arc_attrs:
                total = total + self.ordinal[a].loss(self._unbound(q, i), y[:, col])
            elif self.slot_loss == "l2":
                resid = self._unbound(q, i) - self.fillers(a)[y[:, col]]
                total = total + self.slot_lambda * (resid ** 2).sum(dim=1).mean()
            else:
                total = total + F.cross_entropy(self.s * self._scores(q, i, a), y[:, col])
        return total

    @torch.no_grad()
    def predict(self, q: torch.Tensor) -> torch.Tensor:
        """(N, 4) predictions; columns of attributes that are not encoded are -1."""
        out = torch.full((q.shape[0], len(ATTRS)), -1, dtype=torch.long, device=q.device)
        for i, a in enumerate(self.attrs):
            if a in self.arc_attrs:
                out[:, ATTRS.index(a)] = self.ordinal[a].predict(self._unbound(q, i))
            else:
                out[:, ATTRS.index(a)] = self._scores(q, i, a).argmax(dim=1)
        return out


def build_encoding(name: str, d: int, codebook_seed: int, s_init: float, code: str = "random", code_trials: int = 1,
                   attrs: tuple[str, ...] = ATTRS, arc: bool = False, proto_loss: str = "cosine", slot_loss: str = "ce",
                   slot_lambda: float = 1.0) -> nn.Module:
    if name == "mult_additive":
        return MultAdditiveEncoding(d, codebook_seed, s_init, proto_loss)
    if name == "role_filler":
        return RoleFillerEncoding(make_code(code, d, codebook_seed, code_trials, attrs), s_init, arc=arc,
                                  arc_seed=codebook_seed, proto_loss=proto_loss, slot_loss=slot_loss, slot_lambda=slot_lambda)
    raise ValueError(f"unknown encoding {name!r}")
