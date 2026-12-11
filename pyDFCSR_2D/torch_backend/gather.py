"""
table[idx] with a fast, deterministic backward pass for heavily duplicated indices.

The backward pass of a gather is an accumulating scatter. PyTorch's CUDA kernel for it
(index_put_ with accumulate, also used by index_add_ in deterministic mode) sorts the indices and
sums each run of equal indices serially. When millions of quadrature nodes read a few rows (the
history's per-snapshot frame quantities, the orbit table, the element curvatures, the history field
grid) the runs are hundreds of thousands long: 30-70 ms per call on an RTX 5000 Ada.

History of the fix:
- §18: a masked sum per row when the indices span at most 64 rows (fine for the dipole and the
  chicane), the regular scatter otherwise.
- §24: on BC20 most lookups span hundreds to thousands of rows (far regions metres long, many
  snapshots), so they fell back to the regular scatter: the backward pass of one kick took
  > 450 s against 4 s forward. The backward became aten.embedding_dense_backward (it splits long
  runs of equal indices into parallel pieces; deterministic, no span check), but inside
  torch.compile Inductor decomposed it back into the slow index_put, so the lookup was kept out of
  compilation in gradient mode, which broke the fused integrand into eager pieces.
- §25 (now): the lookup is a registered custom operator, pydfcsr::take, whose backward is a second
  custom operator, pydfcsr::take_backward (the embedding scatter). Inductor treats both as opaque:
  it does not decompose them and does not break the graph around them, so the integrand stays one
  compiled graph in both passes, with the lookups as library calls.
"""
import torch
from torch import Tensor


@torch.library.custom_op('pydfcsr::take', mutates_args=())
def _take_op(table: Tensor, idx: Tensor) -> Tensor:
    return table.index_select(0, idx)


@_take_op.register_fake
def _(table, idx):
    return table.new_empty((idx.shape[0],) + tuple(table.shape[1:]))


@torch.library.custom_op('pydfcsr::take_backward', mutates_args=())
def _take_backward(grad: Tensor, idx: Tensor, n: int) -> Tensor:
    g2 = grad.reshape(idx.numel(), -1)
    out = torch.ops.aten.embedding_dense_backward(g2, idx, n, -1, False)
    return out.reshape((n,) + tuple(grad.shape[1:]))


@_take_backward.register_fake
def _(grad, idx, n):
    return grad.new_empty((n,) + tuple(grad.shape[1:]))


def _setup_context(ctx, inputs, output):
    table, idx = inputs
    ctx.save_for_backward(idx)
    ctx.n = table.shape[0]


def _backward(ctx, grad):
    idx, = ctx.saved_tensors
    return _take_backward(grad, idx, ctx.n), None


_take_op.register_autograd(_backward, setup_context=_setup_context)


def take(table, idx):
    """table[idx] along dim 0 (idx a long tensor of any shape)."""
    if table.requires_grad and torch.is_grad_enabled():
        return _take_op(table, idx.reshape(-1)).reshape(*idx.shape, *table.shape[1:])
    return table[idx]
