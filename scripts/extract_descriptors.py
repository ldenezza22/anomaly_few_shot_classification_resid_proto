"""
extract_descriptors.py: Residual defect descriptors for one MVTec AD category and the
label-free eigengap estimate of its number of defect types.

  1. Frozen DINOv3 ViT-B/16 final-layer patch features at native resolution
     (the image side rounded up to a multiple of 16).
  2. A patch's anomaly score is its cosine distance to the nearest patch of the
     defect-free training images (the memory bank). The threshold is the 99.9th
     percentile of scores on a held-out 10% of those images the seed picks them.
  3. A defect image's descriptor is the L2-normalised mean of (patch - its nearest
     normal patch) over its above-threshold patches (at least 3). The raw descriptor
     is kept for the ablation.

Cached as results/final/descriptors/<category>_seed<seed>.npz for the experiment

    uv run scripts/extract_descriptors.py --category hazelnut
"""

import argparse
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.cluster import SpectralClustering
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_data import REPO_ROOT, index_category  # noqa: E402
from check_model import IMAGENET_MEAN, IMAGENET_STD, load_dinov3  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "final"
SEEDS = (0, 1, 2)
BATCH_SIZE = 16
CALIB_FRAC = 0.1
THR_PERCENTILE = 99.9
MIN_PATCHES = 3
SIM_BUDGET = 2**30
KMAX = 10


class ImageSet(Dataset):
    def __init__(self, paths: list[str], size: int):
        self.paths, self.size = paths, size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB").resize(
                (self.size, self.size), Image.Resampling.BICUBIC
            )
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return (x - IMAGENET_MEAN) / IMAGENET_STD


@torch.inference_mode()
def patch_features(model, paths: list[str], size: int) -> torch.Tensor:
    """L2-normalised patch features [N, g, g, D] on the model's device."""
    c, cuda = model.config, model.device.type == "cuda"
    g = size // c.patch_size
    loader = DataLoader(
        ImageSet(paths, size), batch_size=BATCH_SIZE, num_workers=4, pin_memory=cuda
    )

    feats = torch.empty(
        (len(paths), g, g, c.hidden_size),
        dtype=torch.float16 if cuda else torch.float32,
        device=model.device,
    )
    s = 0
    for x in loader:
        x = x.to(model.device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cuda):
            tokens = model(pixel_values=x).last_hidden_state  # CLS, registers, patches
            patches = tokens[:, 1 + c.num_register_tokens :].reshape(len(x), g, g, -1)
            feats[s : s + len(x)] = F.normalize(patches.float(), dim=-1)
        s += len(x)
    return feats


@torch.inference_mode()
def nearest_normal(
    queries: torch.Tensor, bank: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Cosine distance from each query patch to its nearest bank patch and index.
    """
    chunk = max(1, min(1024, SIM_BUDGET // (len(bank) * bank.element_size())))
    dist = torch.empty(len(queries), device=queries.device)
    idx = torch.empty(len(queries), dtype=torch.long, device=queries.device)
    for s in range(0, len(queries), chunk):
        best, arg = (queries[s : s + chunk] @ bank.T).max(dim=1)
        dist[s : s + chunk] = 1.0 - best.float()
        idx[s : s + chunk] = arg
    return dist, idx


def extract_descriptors(
    model, category: str, seeds, results_dir: Path = RESULTS_DIR, force: bool = False
) -> None:
    """
    Extracts all descriptors given a model (this will be DINOv3)
    """
    out = Path(results_dir) / "descriptors"
    todo = [s for s in seeds if force or not (out / f"{category}_seed{s}.npz").exists()]
    if not todo:
        return
    out.mkdir(parents=True, exist_ok=True)
    train, test = index_category(category)
    test = [
        t for t in test if t[1] != "combined"
    ]  # "combined" mixes several defect types and is unusable for this study setup
    defects = [t for t in test if t[1] != "good"]
    is_defect = np.array([t[1] != "good" for t in test])
    with Image.open(train[0]) as im:
        p = model.config.patch_size
        size = math.ceil(im.size[0] / p) * p
    print(
        f"{category}: {len(train)} train/good, {len(defects)} defect + "
        f"{len(test) - len(defects)} good test images at {size}px"
    )

    train_feats = patch_features(model, train, size)
    test_feats = patch_features(model, [t[0] for t in test], size)
    n_test, g, _, dim = test_feats.shape

    for seed in todo:
        order = list(range(len(train)))
        np.random.default_rng(seed).shuffle(order)
        n_cal = max(1, round(CALIB_FRAC * len(train)))
        bank = train_feats[order[n_cal:]].reshape(-1, dim)
        calib = train_feats[order[:n_cal]].reshape(-1, dim)
        thr = float(
            torch.quantile(
                nearest_normal(calib, bank)[0].float().cpu(), THR_PERCENTILE / 100
            )
        )
        scores, nn_idx = nearest_normal(test_feats.reshape(-1, dim), bank)
        scores, nn_idx = scores.reshape(n_test, g, g), nn_idx.reshape(n_test, g, g)
        image_auroc = float(
            roc_auc_score(
                is_defect, scores.reshape(n_test, -1).max(1).values.cpu().numpy()
            )
        )

        res, raw, n_patches = [], [], []
        for i in np.flatnonzero(is_defect).tolist():
            flat = scores[i].reshape(-1)
            sel = flat > thr
            if int(sel.sum()) < MIN_PATCHES:
                sel = torch.zeros_like(sel)
                sel[flat.topk(MIN_PATCHES).indices] = True
            f = test_feats[i].reshape(-1, dim)[sel].float()
            raw.append(F.normalize(f.mean(0), dim=0))
            res.append(
                F.normalize(
                    (f - bank[nn_idx[i].reshape(-1)[sel]].float()).mean(0), dim=0
                )
            )
            n_patches.append(int(sel.sum()))

        np.savez(
            out / f"{category}_seed{seed}.npz",
            X=torch.stack(res).cpu().numpy().astype(np.float64),
            X_raw=torch.stack(raw).cpu().numpy().astype(np.float64),
            n_patches=np.array(n_patches),
            defect_type=np.array([t[1] for t in defects]),
            path=np.array([t[0] for t in defects]),
            mask_path=np.array([t[2] for t in defects]),
            score_maps=scores[torch.from_numpy(is_defect).to(scores.device)]
            .cpu()
            .numpy()
            .astype(np.float16),
            threshold=thr,
            image_auroc=image_auroc,
            image_size=size,
            category=category,
            seed=seed,
        )
        print(
            f"  seed {seed}: threshold {thr:.4f}, image AUROC {image_auroc:.3f}, "
            f"median patches {int(np.median(n_patches))}"
        )
        del bank, calib, scores, nn_idx
    del train_feats, test_feats
    if model.device.type == "cuda":
        torch.cuda.empty_cache()


def eigengap(X: np.ndarray, seed: int) -> tuple[int, np.ndarray]:
    """
    k at the largest gap among the smallest eigenvalues of the normalised Laplacian of a
    10-nearest-neighbour cosine graph and spectral clustering at that k.
    """
    n = len(X)
    S = np.clip(X @ X.T, 0, None)
    np.fill_diagonal(S, 0)
    keep = np.zeros_like(S, dtype=bool)
    keep[np.arange(n)[:, None], np.argsort(-S, axis=1)[:, : min(10, n - 1)]] = True
    A = np.where(keep | keep.T, S, 0.0)
    d_inv = 1.0 / np.sqrt(np.maximum(A.sum(1), 1e-12))

    # build laplacian
    L = np.eye(n) - d_inv[:, None] * A * d_inv[None, :]
    kmax = max(2, min(KMAX, n - 1))

    # return k
    k = int(np.argmax(np.diff(np.linalg.eigvalsh(L)[: kmax + 1])) + 1)
    if k == 1:
        return k, np.zeros(n, dtype=int)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Graph is not fully connected")
        labels = SpectralClustering(
            n_clusters=k,
            affinity="precomputed",
            assign_labels="cluster_qr",
            random_state=seed,
        ).fit_predict(A)
    return k, labels


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Descriptors and eigengap k for one category."
    )
    ap.add_argument("--category", default="hazelnut")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--force", action="store_true", help="recompute cached descriptors")
    args = ap.parse_args()
    model = load_dinov3()
    extract_descriptors(model, args.category, args.seeds, force=args.force)
    for s in args.seeds:
        d = np.load(RESULTS_DIR / "descriptors" / f"{args.category}_seed{s}.npz")
        print(
            f"seed {s}: eigengap k = {eigengap(d['X'], s)[0]}, "
            f"true k = {len(np.unique(d['defect_type']))}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
