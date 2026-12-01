"""
table[idx] with a fast, deterministic backward pass when the indices span few rows.

The backward pass of a gather is an accumulating scatter. PyTorch's CUDA kernel for it
(index_put_ with accumulate, also used by index_add_ in deterministic mode) sorts the indices and
sums each run of equal indices serially. When millions of quadrature nodes read a few dozen rows
(the history's per-snapshot frame quantities; the orbit table, of which one chunk's s' range
touches only a few rows; the element curvatures) the runs are hundreds of thousands long: 30-70 ms
per call on an RTX 5000 Ada, 93% of a whole backward pass (progress_gpu.md 18). Here, when the
indices span at most SPAN rows, the backward pass is one masked sum per row of the span, which is
deterministic (plain reductions) and costs SPAN passes over the gradient whatever the duplication;
otherwise it is the regular scatter.
"""
import torch

SPAN = 64


class _Take(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table, idx):
        ctx.save_for_backward(idx)
        ctx.shape = table.shape
        return table.index_select(0, idx)

    @staticmethod
    def backward(ctx, g):
        idx, = ctx.saved_tensors
        out = torch.zeros(ctx.shape, dtype=g.dtype, device=g.device)
        if idx.numel() == 0:
            return out, None
        lo, hi = int(idx.min()), int(idx.max())
        if hi - lo + 1 > SPAN:
            return out.index_put_((idx,), g, accumulate=True), None
        view = (-1,) + (1,) * (g.dim() - 1)
        for j in range(lo, hi + 1):
            out[j] = (g * (idx == j).to(g.dtype).view(view)).sum(0)
        return out, None


def take(table, idx):
    """table[idx] along dim 0 (idx a long tensor of any shape)."""
    if table.requires_grad and torch.is_grad_enabled():
        return _Take.apply(table, idx.reshape(-1)).reshape(*idx.shape, *table.shape[1:])
    return table[idx]
