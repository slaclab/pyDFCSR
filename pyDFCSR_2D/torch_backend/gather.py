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
  snapshots), so they fell back to the regular scatter, and the span check synchronised the device
  on every call: the backward pass of one kick took > 450 s against 4 s forward.

Now the backward pass is aten.embedding_dense_backward, the scatter of an embedding lookup. It
sorts the indices and splits long runs of equal indices into parallel pieces. It is deterministic
(bit-identical over repeated calls), needs no span check (no synchronisation), and costs ~1-2 ms
per call for 5e5 indices whatever the duplication: 10-20x the regular scatter on BC20-like
lookups, the same result to round-off (summation order).
"""
import torch


class _Take(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table, idx):
        ctx.save_for_backward(idx)
        ctx.shape = table.shape
        return table.index_select(0, idx)

    @staticmethod
    def backward(ctx, g):
        idx, = ctx.saved_tensors
        n = ctx.shape[0]
        g2 = g.reshape(idx.numel(), -1)
        out = torch.ops.aten.embedding_dense_backward(g2, idx, n, -1, False)
        return out.reshape(ctx.shape), None


@torch.compiler.disable
def _take_grad(table, idx):
    # kept out of torch.compile: Inductor decomposes the embedding backward into the slow
    # accumulating index_put again (60-76 ms per call compiled, 3.5 ms eager; progress_gpu.md 24).
    # Only differentiable runs come here; a run without gradients takes the plain, fused gather.
    return _Take.apply(table, idx.reshape(-1)).reshape(*idx.shape, *table.shape[1:])


def take(table, idx):
    """table[idx] along dim 0 (idx a long tensor of any shape)."""
    if table.requires_grad and torch.is_grad_enabled():
        return _take_grad(table, idx)
    return table[idx]
