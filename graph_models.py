#!/usr/bin/env python3
"""Two more graph architectures over gnn_null's batch format.

Why
---
Point 2 of the review asks for DeepChem's four multitask algorithms. Two of
them are fully-connected and already covered: MultitaskClassifier by
mt_bench's `mt_dnn`, RobustMultitaskClassifier by `robust_mt_dnn`. The other
two are graph models, which is what this file adds:

    gcn    GraphConv-style: mean aggregation over atom neighbours with the
           atom's own features concatenated, stacked `depth` times.
           DeepChem's GraphConvModel.
    attfp  attention-weighted neighbour aggregation with a GRU update, and a
           super-node readout that attends over the molecule's atoms.
           AttentiveFP.

Both take gnn_null's batch tuple unchanged, so they inherit its featuriser,
and both are built with n_out = number of tasks, which makes the single-task
control the identical architecture with n_out = 1. That identity is the whole
point: comparing an MT graph net against a single-task forest would measure
architecture, not multitasking.

The padding trap
----------------
batch_graphs puts a zero row at index 0 of f_atoms and f_bonds, and pads a2b
with 0. So `a2b == 0` means "no bond here", and b2a[0] == 0 points at the pad
atom. After the first linear layer the pad atom's hidden vector is NOT zero --
it is the layer's bias -- so summing over padded slots quietly injects bias
into every atom's neighbourhood, and mean aggregation divides by the padded
width instead of the real degree. Both models therefore mask on (a2b != 0)
and divide by the true neighbour count. This is the kind of bug that does not
crash and does not show up except as a model that mysteriously underperforms.

Isolated atoms (no bonds at all) have an all-False mask. Sum aggregation is
then zero, which is fine; attention softmax over an all -inf row is NaN,
which is not, so attfp repairs those rows explicitly.
"""
from __future__ import annotations


def build(arch, n_out, hidden=300, depth=3, dropout=0.0):
    """Construct a graph model. Imported lazily so mt_bench stays importable
    without torch for --list and the analysis path."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import gnn_null as G

    ATOM_FDIM = G.ATOM_FDIM

    def neighbours(a2b, b2a):
        """(neighbour atom indices, bool mask) from the bond-level tables."""
        return b2a[a2b], (a2b != 0)

    class GCN(nn.Module):
        """GraphConv: h_v <- relu(W [h_v ; mean_{u in N(v)} h_u])."""

        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(ATOM_FDIM, hidden)
            self.layers = nn.ModuleList(
                [nn.Linear(2 * hidden, hidden) for _ in range(depth)])
            self.drop = nn.Dropout(dropout)
            self.ffn = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                     nn.Dropout(dropout), nn.Linear(hidden, n_out))

        def forward(self, batch, extra=None):
            f_atoms, f_bonds, a2b, b2a, b2rev, scope = batch
            nbr, mask = neighbours(a2b, b2a)
            m = mask.unsqueeze(-1).to(f_atoms.dtype)
            deg = m.sum(1).clamp(min=1.0)
            h = F.relu(self.inp(f_atoms))
            for W in self.layers:
                agg = (h[nbr] * m).sum(1) / deg
                h = self.drop(F.relu(W(torch.cat([h, agg], dim=1))))
            mols = torch.stack([h[a:a + n].mean(dim=0) for a, n in scope])
            if extra is not None:
                mols = torch.cat([mols, extra], dim=1)
            return self.ffn(mols)

    class AttentiveFP(nn.Module):
        """Attention over neighbours, GRU update, attentive molecule readout."""

        def __init__(self, readout_steps=2):
            super().__init__()
            self.steps = readout_steps
            self.inp = nn.Linear(ATOM_FDIM, hidden)
            self.align = nn.ModuleList(
                [nn.Linear(2 * hidden, 1) for _ in range(depth)])
            self.ctx = nn.ModuleList(
                [nn.Linear(hidden, hidden) for _ in range(depth)])
            self.gru = nn.ModuleList(
                [nn.GRUCell(hidden, hidden) for _ in range(depth)])
            self.mol_align = nn.Linear(2 * hidden, 1)
            self.mol_gru = nn.GRUCell(hidden, hidden)
            self.drop = nn.Dropout(dropout)
            self.ffn = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                     nn.Dropout(dropout), nn.Linear(hidden, n_out))

        def forward(self, batch, extra=None):
            f_atoms, f_bonds, a2b, b2a, b2rev, scope = batch
            nbr, mask = neighbours(a2b, b2a)
            h = F.relu(self.inp(f_atoms))

            for lyr in range(depth):
                hn = h[nbr]                                   # (A, maxb, H)
                hs = h.unsqueeze(1).expand_as(hn)
                e = self.align[lyr](torch.cat([hs, hn], dim=-1)).squeeze(-1)
                e = e.masked_fill(~mask, float("-inf"))
                a = torch.softmax(e, dim=1)
                # atoms with no bonds give an all -inf row -> NaN; zero them
                a = torch.nan_to_num(a, nan=0.0)
                ctxv = (a.unsqueeze(-1) * self.ctx[lyr](hn)).sum(dim=1)
                h = self.drop(self.gru[lyr](ctxv, h))

            mols = []
            for a_off, n in scope:
                ha = h[a_off:a_off + n]
                mv = ha.mean(dim=0, keepdim=True)
                for _ in range(self.steps):
                    e = self.mol_align(
                        torch.cat([mv.expand(n, -1), ha], dim=-1))
                    mv = self.mol_gru((torch.softmax(e, dim=0) * ha)
                                      .sum(dim=0, keepdim=True), mv)
                mols.append(mv.squeeze(0))
            mols = torch.stack(mols)
            if extra is not None:
                mols = torch.cat([mols, extra], dim=1)
            return self.ffn(mols)

    if arch == "gcn":
        return GCN()
    if arch == "attfp":
        return AttentiveFP()
    if arch == "dmpnn":
        return G.DMPNN(hidden, depth, dropout, 0, n_out)
    raise ValueError(f"unknown graph architecture {arch!r}")


# --------------------------------------------------------------------------
def _selftest():
    """Shapes, gradients and the padding guard, on real MolGraphs.

    Includes a single atom with no bonds, which is the case that makes an
    unguarded attention softmax return NaN.
    """
    import numpy as np
    import torch
    import gnn_null as G

    smiles = ["CCO", "c1ccccc1", "O", "CC(=O)Oc1ccccc1C(=O)O", "[Na+]"]
    graphs = {i: G.MolGraph(s) for i, s in enumerate(smiles)}
    batch = G.batch_graphs([graphs[i] for i in range(len(smiles))], "cpu")
    f_atoms, f_bonds, a2b, b2a, b2rev, scope = batch
    print(f"batch: {f_atoms.shape[0]} atom rows, {f_bonds.shape[0]} bond rows, "
          f"a2b {tuple(a2b.shape)}, {len(scope)} molecules")
    print(f"pad slots in a2b: {(a2b == 0).sum().item()} of {a2b.numel()}")

    for arch in ("gcn", "attfp", "dmpnn"):
        for n_out in (1, 7):
            m = build(arch, n_out, hidden=32, depth=2, dropout=0.1)
            out = m(batch)
            assert out.shape == (len(smiles), n_out), (arch, n_out, out.shape)
            assert torch.isfinite(out).all(), f"{arch}: non-finite output"
            out.sum().backward()
            g = [p.grad for p in m.parameters() if p.grad is not None]
            assert g and all(torch.isfinite(x).all() for x in g), \
                f"{arch}: non-finite gradient"
            n = sum(p.numel() for p in m.parameters())
            print(f"  {arch:6s} n_out={n_out}  out {tuple(out.shape)}  "
                  f"{n:,} params  finite fwd+bwd")

    # the single-task control must be the same architecture, not a different one
    a = build("gcn", 1, hidden=32, depth=2)
    b = build("gcn", 9, hidden=32, depth=2)
    sa = {k: tuple(v.shape) for k, v in a.state_dict().items()}
    sb = {k: tuple(v.shape) for k, v in b.state_dict().items()}
    diff = [k for k in sa if sa[k] != sb[k]]
    print(f"  gcn n_out=1 vs n_out=9 differ only in: {diff}")
    assert all("ffn.3" in k for k in diff), \
        "ST and MT differ outside the output layer -- comparison invalid"
    print("selftest OK")


if __name__ == "__main__":
    _selftest()
