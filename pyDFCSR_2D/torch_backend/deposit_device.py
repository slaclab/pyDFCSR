"""
DF_tracker_comoving.get_DF with the deposit on the torch device, for the torch backend
(CSR_computation.torch_deposit). For 1e6 particles the numpy get_DF costs ~0.5 s per snapshot on the
CPU, a third of a BC20 run (progress_gpu.md §14), almost all of it numpy passes over the particle
arrays (masks, weights, fits), not the deposit itself.

The structural decisions stay numpy and exactly as in get_DF: the quantile window, the peak window
and its rate limiter, the z smoothing cap (smoothing_res_fwhm) and the adaptive-smoothing weights
(from the deposited density). The deposit, the fits, the smoothing and the derivatives are
torch_backend.deposit.get_DF_rms / get_DF_windowed on the device, and their results are written
into the tracker as get_DF would (fields, frame, window, f_window, res_z, clip and edge checks), so
the history, the layout and the numba kernels see the same tracker state. Values agree with the
numpy deposit to round-off.
"""
import numpy as np
import torch

from .deposit import get_DF_rms, get_DF_windowed

F64 = torch.float64


def _np(v):
    return v.detach().cpu().numpy() if torch.is_tensor(v) else v


def window_structure_np(tr, z):
    """The structural head of DF_tracker_comoving._get_DF_quantile (numpy, the same code)."""
    from ..peakfind import peak_fwhm, window_weight
    lo, hi = np.quantile(z, [tr.frame_quantile, 1.0 - tr.frame_quantile])
    margin = tr.frame_margin * (hi - lo)
    if tr.frame == 'peak':
        lo, hi, m_lo, m_hi = tr._peak_window(z, lo, hi, margin)
        z_bar = 0.5 * ((lo - m_lo) + (hi + m_hi))
        sigma_z = 0.5 * ((hi + m_hi) - (lo - m_lo)) / float(tr.zlim)
    else:
        m_lo = m_hi = margin
        z_bar = 0.5 * (lo + hi)
        sigma_z = (0.5 * (hi - lo) + margin) / float(tr.zlim)
    sel = window_weight(z, lo, hi, m_lo, m_hi) > 0.0
    sz = tr.smoothing_sigma if tr.smoothing_sigma_z is None else tr.smoothing_sigma_z
    fw_pk = peak_fwhm(z[sel])
    if tr.smoothing_res_fwhm:
        fw = tr._peak_fw if tr.frame == 'peak' else fw_pk
        r = tr.smoothing_res_fwhm * fw / (tr.delta_w * sigma_z)
        sz = min(sz, max(np.sqrt(max(r * r - 2.0 / 3.0, 0.0)), tr.smoothing_min_bins))
    return dict(window=(float(lo), float(hi), float(m_lo), float(m_hi)), z_bar=float(z_bar),
                sigma_z=float(sigma_z), sz=float(sz), adaptive=None), fw_pk


def get_DF_device(tr, x, z, px, t, device):
    """tr.get_DF(x, z, px, t) with the deposit on `device`; x, z, px numpy arrays."""
    if tr.frame == 'auto':
        raise RuntimeError("frame 'auto' must be resolved before the first deposit")
    dev = torch.device(device)
    T = lambda a: torch.as_tensor(np.ascontiguousarray(a, dtype=np.float64), dtype=F64, device=dev)
    xt, zt, pt = T(x), T(z), T(px)
    npart = len(z)
    with torch.no_grad():
        if tr.frame == 'rms':
            fields, fr = get_DF_rms(tr, xt, zt, pt)
            f_window, sz_peak = 1.0, None
        else:
            st, fw_pk = window_structure_np(tr, z)

            def adaptive_fn(density):
                if not tr.smoothing_adaptive:
                    return None, None, st['sz']
                levels, W, sz_peak = tr._adaptive_weights(density, npart, st['sz'])
                return levels, W, sz_peak
            fields, fr = get_DF_windowed(tr, xt, zt, pt, st, adaptive_fn=adaptive_fn)
            f_window, sz_peak = float(fr['f_window']), float(fr['sz_peak'])
    density, density_u, density_w, vx, vx_u = (_np(f) for f in fields)
    tr.density, tr.density_u, tr.density_w, tr.vx, tr.vx_u = density, density_u, density_w, vx, vx_u
    tr.poly_coeffs = _np(fr['poly_coeffs'])
    tr.xi_bar, tr.z_bar = float(fr['xi_bar']), float(fr['z_bar'])
    tr.sigma_xi, tr.sigma_z = float(fr['sigma_xi']), float(fr['sigma_z'])
    tr.curv_c2, tr.curv_c3 = float(fr['curv_c2']), float(fr['curv_c3'])
    tr.vx_coef = _np(fr['vx_coef'])
    tr.t = t
    tr.delta_xi_phys = tr.delta_u * tr.sigma_xi
    tr.delta_z_phys = tr.delta_w * tr.sigma_z
    tr.clipped = 1.0 - float(fr['captured']) / f_window
    if tr.clipped > tr.clip_warn:
        tr._warn_clip(f'  [DF_tracker_comoving] warning: {100*tr.clipped:.2f}% of the '
                      f'{"windowed " if tr.frame != "rms" else ""}charge fell outside the grid or in its u edge '
                      f'taper at t = {t:.4f}')
    tr._check_edge(density, t)
    if tr.frame != 'rms':
        tr.window = st['window']
        tr.f_window = f_window
        tr.sz_used = st['sz']
        tr.adaptive_levels = fr['adaptive']
        tr.res_z = tr.delta_z_phys * np.sqrt(sz_peak * sz_peak + 2.0 / 3.0)
        tr.res_log.append((t, fw_pk, tr.res_z, f_window))
