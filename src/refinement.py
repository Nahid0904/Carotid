import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, label


def clean_components(mask: np.ndarray, keep_k: int = 2, min_rel: float = 0.20) -> np.ndarray:
    """Retain up to keep_k largest connected components above min_rel of primary size."""
    m = np.asarray(mask, dtype=bool)
    lbl, n = label(m)
    if n <= 1:
        return m
    sizes = np.bincount(lbl.ravel())[1:]
    order = np.argsort(sizes)[::-1]
    top = sizes[order[0]]
    keep = [int(idx) + 1 for idx in order[:keep_k] if sizes[idx] >= min_rel * top]
    return np.isin(lbl, keep)


def tv_probability_refine(prob, weight=0.12, steps=8):
    # Simple probability smoothing comparator, NOT the paper's CMF algorithm.
    p = np.asarray(prob, np.float32).copy()
    for _ in range(steps):
        for c in range(p.shape[0]):
            p[c] = (1 - weight) * p[c] + weight * gaussian_filter(p[c], sigma=0.6)
        p = np.clip(p, 1e-7, None)
        p /= p.sum(axis=0, keepdims=True)
    return p


def entropy(prob):
    p = np.clip(prob, 1e-8, 1.0)
    return -(p * np.log(p)).sum(axis=0) / np.log(prob.shape[0])


def boundary_band(mask, radius=2):
    m = mask.astype(bool)
    edge = m ^ binary_erosion(m)
    return binary_dilation(edge, iterations=max(1, int(radius)))


def _anisotropic_divergence(image: np.ndarray, conductance: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute conservative Perona-Malik divergence div(c(|grad I|) * grad I)."""
    grads = np.gradient(image)
    grad_mag = np.sqrt(sum(g * g for g in grads))
    edge_weight = np.exp(-((grad_mag / (conductance + 1e-8)) ** 2))
    div = np.zeros_like(image, dtype=np.float32)
    for ax, g in enumerate(grads):
        div += np.gradient(edge_weight * g, axis=ax)
    return div, edge_weight


def dynamic_cgbpe(image, prob):
    """Per-case adaptive edge-preserving diffusion and boundary sharpening."""
    image = np.asarray(image, np.float32)
    pred = prob.argmax(axis=0)
    band = boundary_band(pred > 0, 3)
    ent = entropy(prob)
    vals = ent[band] if band.any() else ent.ravel()
    ent_thr = float(np.quantile(vals, 0.65))
    selected = band & (ent >= ent_thr)

    residual = image - gaussian_filter(image, sigma=1.0)
    noise = float(1.4826 * np.median(np.abs(residual - np.median(residual))))
    grads = np.gradient(image)
    grad = np.sqrt(sum(g * g for g in grads))
    conductance = float(np.clip(np.quantile(grad, 0.75), 0.025, 0.4))
    mean_unc = float(ent[selected].mean()) if selected.any() else float(ent.mean())
    strength = float(np.clip((noise / 0.12) * (0.35 + 0.65 * mean_unc), 0.04, 0.85))
    n_iter = int(np.clip(round(2 + 18 * noise * (0.5 + mean_unc)), 2, 20))

    cfl_cap = 0.20 if image.ndim == 2 else 0.14
    dt = min(strength / n_iter, cfl_cap)
    enhanced = image.copy()
    last_edge_weight = np.ones_like(image, dtype=np.float32)
    for _ in range(n_iter):
        div, last_edge_weight = _anisotropic_divergence(enhanced, conductance)
        enhanced = np.clip(enhanced + dt * div, 0.0, 1.0)

    # Mild edge-selective contrast sharpening along strong boundary gradients
    detail = enhanced - gaussian_filter(enhanced, sigma=1.2)
    sharp_gain = float(np.clip(0.22 * (1.0 - min(noise / 0.15, 0.7)), 0.05, 0.22))
    boundary_focus = 1.0 - last_edge_weight
    enhanced = np.clip(enhanced + sharp_gain * boundary_focus * detail, 0.0, 1.0)

    return (
        enhanced.astype(np.float32),
        selected,
        {
            "noise_sigma": noise,
            "entropy_threshold": ent_thr,
            "enhancement_strength": strength,
            "diffusion_iterations": n_iter,
            "conductance": conductance,
            "selected_fraction": float(selected.mean()),
            "mean_selected_entropy": mean_unc,
        },
    )


def run_cgbpe(model, x, device):
    import torch

    model.eval()
    with torch.no_grad():
        p = torch.softmax(model(x.to(device)), 1)[0].cpu().numpy()
    image = x[0, 0].cpu().numpy()
    enhanced, region, stats = dynamic_cgbpe(image, p)
    xt = torch.from_numpy(enhanced[None, None]).float().to(device)
    with torch.no_grad():
        p2 = torch.softmax(model(xt), 1)[0].cpu().numpy()

    out = p.copy()
    if region.any():
        ent1 = entropy(p)
        ent2 = entropy(p2)
        # Blend refined probabilities weighted by uncertainty and entropy reduction
        alpha = np.where(ent2[region] <= ent1[region], 0.85, 0.45).astype(np.float32)
        out[:, region] = alpha[None, :] * p2[:, region] + (1.0 - alpha[None, :]) * p[:, region]
    out /= np.maximum(out.sum(axis=0, keepdims=True), 1e-8)
    return p, out, stats
