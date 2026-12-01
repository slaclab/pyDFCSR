"""
The near-adapt node construction (LayoutMixin._g_near_adapt_nodes) for all mesh points at once, for
the batched layout of the torch backend (CSR_computation.torch_bands).

Per point the algorithm is the per-point one: scan the column's retarded source at the fixed
near-region nodes, bisect every interval whose retarded z moves by more than near_adapt_scan_dz *
res_z inside the history's z support (or that holds a support edge), at most 4 rounds and
near_adapt_max_scan points, then equidistribute the monitor 1/h_fixed + |d(rho/rho_max)/ds'|/eps,
graded to near_adapt_max_ratio. Here every round handles all points together on the device: one band
solve (torch_backend.bands_t) and one density lookup (torch_backend.interp on the kick's history) for
all of them, and the interval bookkeeping on flat tensors with a segment id per point. Only the
final per-segment steps (gradient, grading, inverse CDF; _final_nodes) run in numba on the CPU: the
grading is a sequential recurrence, and the copy is small. The result agrees with the per-point code
to round-off (the summation order of a few reductions and the density interpolation differ, ~1e-13);
the numba path keeps the per-point code and stays bit-identical.

Before 2026-12-01 the rounds ran in numpy and the density came from the numba interpolant on the
CPU, with the band solve's results copied back each round: 0.76 s per BC20 kick (progress_gpu.md 22).
"""
import math

import numpy as np
import torch
from numba import njit

from ..layout import _grade_log_monitor
from .history import F64, History
from .interp import comoving_fields


@njit(cache=True)
def _final_nodes(sp, rho, bounds, s_obs, a_obs, b_obs, base_n, floor, g, use_floor, eps, lr, max_nodes):
    """
    The final steps of _g_near_adapt_nodes for every segment (one per point): the monitor
    1/h_fixed + |d(rho/rho_max)/ds'|/eps (np.gradient's formula), graded, its cumulative integral F
    and the inverse CDF at max(n, base size) equidistant values of F. Returns the nodes (flat), the
    count per segment (0: keep the base layout) and whether any count was capped.
    """
    n_seg = bounds.size - 1
    counts = np.zeros(n_seg, dtype=np.int64)
    want = np.zeros(n_seg, dtype=np.int64)
    capped = False
    Fs = np.zeros(sp.size)
    for j in range(n_seg):
        lo, hi = bounds[j], bounds[j + 1]
        n = hi - lo
        rmax = 0.0
        for i in range(lo, hi):
            if rho[i] > rmax:
                rmax = rho[i]
        if not rmax > 0.0 or n < 2:
            continue
        m = np.empty(n)
        for i in range(n):
            f_i = sp[lo + i]
            if use_floor:
                h = max(floor, g * abs(f_i - s_obs[j]))
            else:
                h = (b_obs[j] - a_obs[j]) / max(base_n[j] - 1, 1)
            if i == 0:
                gr = (rho[lo + 1] - rho[lo]) / rmax / (sp[lo + 1] - sp[lo])
            elif i == n - 1:
                gr = (rho[hi - 1] - rho[hi - 2]) / rmax / (sp[hi - 1] - sp[hi - 2])
            else:
                d1 = sp[lo + i] - sp[lo + i - 1]
                d2 = sp[lo + i + 1] - sp[lo + i]
                gr = (-(d2) / (d1 * (d1 + d2)) * rho[lo + i - 1] + (d2 - d1) / (d1 * d2) * rho[lo + i]
                      + d1 / (d2 * (d1 + d2)) * rho[lo + i + 1]) / rmax
            gr = abs(gr)
            if not math.isfinite(gr):
                gr = 0.0
            m[i] = 1.0 / h + gr / eps
        lm = _grade_log_monitor(np.log(m), sp[lo + 1:hi] - sp[lo:hi - 1], lr)
        F = 0.0
        Fs[lo] = 0.0
        for i in range(1, n):
            F += 0.5 * (math.exp(lm[i]) + math.exp(lm[i - 1])) * (sp[lo + i] - sp[lo + i - 1])
            Fs[lo + i] = F
        if not math.isfinite(F):
            continue
        k = int(math.ceil(F)) + 1
        if k > max_nodes:
            capped = True
            k = max_nodes
        want[j] = max(k, base_n[j])
    total = 0
    for j in range(n_seg):
        total += want[j]
    nodes = np.empty(total)
    pos = 0
    for j in range(n_seg):
        k = want[j]
        if k == 0:
            continue
        lo, hi = bounds[j], bounds[j + 1]
        Fj = Fs[lo:hi]
        q = np.linspace(0.0, Fj[-1], k)
        nodes[pos:pos + k] = np.interp(q, Fj, sp[lo:hi])
        counts[j] = k
        pos += k
    return nodes, counts, capped


def _scan(sim, H, s_obs, x_obs, t, sp, n_iter):
    """_g_column_scan for flat columns (one observer per column), on the device: (z_ret, rho) at the band axis."""
    _, branches = sim._band_solver(s_obs, x_obs, t, sp, n_iter=n_iter, scale_bands=True, as_tensor=True)
    zr = torch.full_like(sp, float('nan'))
    rho = torch.zeros_like(sp)
    for br in branches:
        live = br['live']
        if not bool(live.any()):
            continue
        t_ret = t - br['r'][live]
        z_ret = sp[live] - t_ret
        r_b = comoving_fields(H, br['xp'][live], z_ret, t_ret)[0]
        take = torch.zeros_like(live)
        take[live] = r_b >= rho[live]
        rb_full = torch.zeros_like(sp)
        rb_full[live] = r_b
        zr_full = torch.full_like(sp, float('nan'))
        zr_full[live] = z_ret
        rho = torch.where(take, rb_full, rho)
        zr = torch.where(take, zr_full, zr)
    return zr, rho


def _sort_by_seg(seg, sp):
    """Order by (seg, sp), as np.lexsort((sp, seg))."""
    o1 = torch.sort(sp, stable=True).indices
    o2 = torch.sort(seg[o1], stable=True).indices
    return o1[o2]


def near_adapt_batch(sim, reqs, device="cpu", H=None):
    """Near-region nodes for the requests [(s, x, t, a, b, base), ...]; returns a list of numpy arrays."""
    ip = sim.integration_params
    tr = sim.DF_tracker
    out = [np.asarray(r[5], dtype=float) for r in reqs]
    res_z = sim._deposition_resolution()[0]
    if not res_z > 0:
        return out
    dev = torch.device(device)
    if H is None:
        H = History.from_tracker(tr, dev)
    t = reqs[0][2]
    delta = ip.near_adapt_scan_dz * res_z
    n_hist = len(tr.time_log)
    zb, sz = np.asarray(tr.z_bar_arr)[:n_hist], np.asarray(tr.sigma_z_arr)[:n_hist]
    z_lo, z_hi = float(np.min(zb + tr.w_start * sz)), float(np.max(zb + tr.w_end * sz))
    act = [i for i, r in enumerate(reqs) if np.size(r[5]) >= 3]
    if not act:
        return out
    T = lambda a, dt=F64: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
    n_seg = len(act)
    S = T([reqs[i][0] for i in act])
    X = T([reqs[i][1] for i in act])
    sizes0 = [np.size(reqs[i][5]) for i in act]
    seg = T(np.repeat(np.arange(n_seg), sizes0), torch.long)
    sp = T(np.concatenate([np.asarray(reqs[i][5], dtype=float) for i in act]))
    with torch.no_grad():
        zr, rho = _scan(sim, H, S[seg], X[seg], t, sp, ip.near_adapt_scan_iter)
        done = torch.zeros(n_seg, dtype=torch.bool, device=dev)
        max_scan = ip.near_adapt_max_scan
        for _ in range(4):
            size = torch.bincount(seg, minlength=n_seg)
            done |= size >= max_scan
            same = seg[1:] == seg[:-1]                      # interval j = (j, j+1) inside a segment
            ds = sp[1:] - sp[:-1]
            dz = (zr[1:] - zr[:-1]).abs()
            lo = torch.fmin(zr[:-1], zr[1:])
            hi = torch.fmax(zr[:-1], zr[1:])
            edge = (torch.isnan(zr[:-1]) != torch.isnan(zr[1:])) & (ds > delta)
            need = same & (((dz > delta) & (hi > z_lo) & (lo < z_hi)) | edge) & ~done[seg[:-1]]
            sg = seg[:-1][need]
            done |= torch.bincount(sg, minlength=n_seg) == 0   # a segment with nothing to split stops
            if not bool(need.any()):
                break
            k = torch.where(edge, torch.full_like(dz, 2.0),
                            torch.clamp(torch.ceil(torch.nan_to_num(dz, nan=0.0) / delta), max=64.0))[need].long()
            room = torch.clamp(max_scan - size, min=0)
            want = torch.zeros(n_seg, dtype=torch.long, device=dev).index_add(0, sg, k - 1)
            over = want > room
            if bool(over.any()):
                f = room.to(F64) / torch.clamp(want, min=1).to(F64)
                k = torch.where(over[sg], torch.clamp(torch.floor(k.to(F64) * f[sg]), min=1.0).long(), k)
            a0, a1 = sp[:-1][need], sp[1:][need]
            km1 = k - 1
            idx = torch.repeat_interleave(torch.arange(k.numel(), device=dev), km1)
            if idx.numel() == 0:
                break
            j = torch.arange(idx.numel(), device=dev) - torch.repeat_interleave(torch.cumsum(km1, 0) - km1, km1) + 1
            new = a0[idx] + (a1[idx] - a0[idx]) * j.to(F64) / k[idx].to(F64)
            nseg = sg[idx]
            zm, rm = _scan(sim, H, S[nseg], X[nseg], t, new, ip.near_adapt_scan_iter)
            # merge per segment, sorted, duplicates dropped (the old point kept), as np.unique does
            seg_all = torch.cat([seg, nseg])
            sp_all = torch.cat([sp, new])
            order = _sort_by_seg(seg_all, sp_all)
            seg_all, sp_all = seg_all[order], sp_all[order]
            keep = torch.ones(seg_all.numel(), dtype=torch.bool, device=dev)
            keep[1:] = (seg_all[1:] != seg_all[:-1]) | (sp_all[1:] != sp_all[:-1])
            seg, sp = seg_all[keep], sp_all[keep]
            zr = torch.cat([zr, zm])[order][keep]
            rho = torch.cat([rho, rm])[order][keep]
        counts = torch.bincount(seg, minlength=n_seg)
        hit = bool((counts >= max_scan).any())
        sp_np, rho_np, cnt = sp.cpu().numpy(), rho.cpu().numpy(), counts.cpu().numpy()
    if hit:
        sim._note('adapt_scan', f'  [near_adapt] WARNING at s = {t:.4f} m: the column scan hit '
                                f'near_adapt_max_scan = {ip.near_adapt_max_scan} points before resolving '
                                f'{delta*1e6:.3g} um of retarded z per interval.', every_rank=True)
    # the final per-point steps of _g_near_adapt_nodes, in one numba pass over the segments
    bounds = np.r_[0, np.cumsum(cnt)].astype(np.int64)
    floor = ip.near_cell * sim.beam._sigma_x_transform
    g = ip.near_grade
    use_floor = bool(ip.near_cell and g and floor > 0.0)
    S_np = np.array([reqs[i][0] for i in act], dtype=float)
    A = np.array([reqs[i][3] for i in act], dtype=float)
    B = np.array([reqs[i][4] for i in act], dtype=float)
    base_n = np.array(sizes0, dtype=np.int64)
    nodes, counts_f, capped = _final_nodes(sp_np, rho_np, bounds, S_np, A, B, base_n, float(floor), float(g),
                                           use_floor, float(ip.near_adapt_eps), float(np.log(ip.near_adapt_max_ratio)),
                                           int(ip.near_adapt_max_nodes))
    # nodes + [a, s, b], sorted and unique per segment, inside [a, b]
    has = counts_f > 0
    nseg_id = np.repeat(np.arange(n_seg), counts_f)
    extra_id = np.repeat(np.flatnonzero(has), 3)
    extra = np.stack([A, S_np, B], axis=1)[has].ravel()
    ids = np.concatenate([nseg_id, extra_id])
    vals = np.concatenate([nodes, extra])
    order = np.lexsort((vals, ids))
    ids, vals = ids[order], vals[order]
    keep = np.r_[True, (ids[1:] != ids[:-1]) | (vals[1:] != vals[:-1])] & (vals >= A[ids]) & (vals <= B[ids])
    ids, vals = ids[keep], vals[keep]
    cuts = np.searchsorted(ids, np.arange(n_seg + 1))
    for jj in np.flatnonzero(has):
        out[act[jj]] = vals[cuts[jj]:cuts[jj + 1]]
    if capped:
        sim._note('adapt_nodes', f'  [near_adapt] WARNING at s = {t:.4f} m: near-region nodes capped at '
                                 f'near_adapt_max_nodes = {ip.near_adapt_max_nodes}.', every_rank=True)
    return out
