"""
classify_anomalies.py: Few-shot defect-type classification. With K labelled defect
images per type (K = 1, 2, 3, 5), sort the remaining defect images of the category.

  prototype      no training: each type's prototype is the mean of its shots' residual
                 descriptors. a query goes to the most cosine-similar prototype
  prototype_raw  ablation: the same on the raw descriptors
  head           a residual MLP on the descriptors trained as a prototypical network on
                 the OTHER categories, then used like prototype. The number of episodes
                 is chosen on 3 of the training categories (0 = prototype).
  head_fixed     the same head trained for a fixed 3000 episodes
  resnet         ImageNet ResNet-50 fine-tuned on the shots at 448 px (first 5 draws only)

All methods use the same draws of shots. Output: results/final/few_shot/<method>.csv,
one row per category x shots x draw.

    uv run scripts/classify_anomalies.py --methods prototype prototype_raw
"""

import argparse
import copy
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from sklearn.metrics import adjusted_rand_score, f1_score
from torch import nn
from transformers import ResNetModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_data import CATEGORIES
from check_model import IMAGENET_MEAN, IMAGENET_STD, RESNET_ID, model_dir
from extract_descriptors import RESULTS_DIR

# all different methods compared in the paper
METHODS = ("prototype", "prototype_raw", "head", "head_fixed", "resnet")
# seeding for shot draws
DESCRIPTOR_SEED = 0
SHOTS = (1, 2, 3, 5)
N_DRAWS = 100
# lightweight head
HEAD_HIDDEN = 1024
HEAD_DROPOUT = 0.1
HEAD_EPISODES = 3000
HEAD_QUERIES = 5  # per type per episode
HEAD_LR = 1e-3
HEAD_WEIGHT_DECAY = 1e-4
HEAD_VAL_CATEGORIES = 3
HEAD_EVAL_EVERY = 100
# ResNet-50 config
CONV_DRAWS = 5
CONV_SIZE = 448
CONV_STEPS = 100
CONV_BATCH = 16
CONV_LR_BACKBONE = 1e-4
CONV_LR_HEAD = 1e-3


def make_draws(
    y: np.ndarray, shots: int, n: int, seed: tuple[int, ...]
) -> list[np.ndarray]:
    """
    n random support sets of `shots` images per type. The rest are queries.
    """
    rng = np.random.default_rng(list(seed))
    return [
        np.concatenate(
            [
                rng.choice(np.flatnonzero(y == t), shots, replace=False)
                for t in np.unique(y)
            ]
        )
        for _ in range(n)
    ]


def prototype_predict(
    Zs: np.ndarray, ys: np.ndarray, Zq: np.ndarray, k: int
) -> np.ndarray:
    """
    Args:
        Zs: the support descriptors (labelled examples) in shape (n_support, D) where D is the descriptor
        ys: the defect type of each support example
        Zq: the query descriptors (images to classify) in shape (n_query, D)
        k: number of defect types
    Returns:
        np.ndarray: array of cossine similarities
    """

    # stack prototypes
    protos = np.stack([Zs[ys == t].mean(0) for t in range(k)])

    # noramlize prototypes
    protos /= np.linalg.norm(protos, axis=1, keepdims=True)

    # eq 5 in paper.
    # assign each query to the prototype with highest cossine similarity
    return np.argmax(Zq @ protos.T, axis=1)


class ProtoHead(nn.Module):
    """
    x -> normalise(x + MLP(x)). The last layer starts at zero, so training starts
    from the plain prototypes.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, HEAD_HIDDEN),
            nn.GELU(),
            nn.Dropout(HEAD_DROPOUT),
            nn.Linear(HEAD_HIDDEN, dim),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.log_scale: nn.Parameter = nn.Parameter(torch.tensor(math.log(10.0)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x + self.mlp(x), dim=-1)


def train_head(
    train: list[dict], episodes: int, val: list[dict] | None = None
) -> tuple[ProtoHead, int]:
    """
    Prototypical-network episodes on the training categories. With val, the head is
    scored on those categories every HEAD_EVAL_EVERY episodes (and before training) and
    the best head and its number of episodes are returned.
    """
    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    head = ProtoHead(train[0]["X"].shape[1])
    opt = torch.optim.AdamW(
        head.parameters(), lr=HEAD_LR, weight_decay=HEAD_WEIGHT_DECAY
    )
    data = [(torch.from_numpy(c["X"]), c["y"]) for c in train]

    # Validation
    def val_accuracy() -> float:
        head.eval()
        accs = []
        with torch.no_grad():
            for c, draws in val_draws:
                Z = head(torch.from_numpy(c["X"])).numpy()
                for sup in draws:
                    q = np.setdiff1d(np.arange(len(c["y"])), sup)
                    accs.append(
                        float(
                            (
                                prototype_predict(
                                    Z[sup], c["y"][sup], Z[q], len(c["types"])
                                )
                                == c["y"][q]
                            ).mean()
                        )
                    )
        head.train()
        return float(np.mean(accs))

    if val:
        val_draws = [
            (c, make_draws(c["y"], s, 10, (99, i, s)))
            for i, c in enumerate(val)
            for s in (1, 3)
        ]
        best, best_ep, best_state = val_accuracy(), 0, copy.deepcopy(head.state_dict())

    # Training
    head.train()
    for ep in range(1, episodes + 1):
        X, y = data[rng.integers(len(data))]
        k = int(y.max()) + 1
        shots = int(rng.choice(SHOTS))
        s_idx, q_idx, q_lab = [], [], []
        for t in range(k):
            idx = rng.permutation(np.flatnonzero(y == t))
            s_idx.append(idx[:shots])
            q = idx[shots : shots + HEAD_QUERIES]
            q_idx.append(q)
            q_lab += [t] * len(q)
        Z = head(X[np.concatenate(s_idx + q_idx)])
        protos = F.normalize(Z[: k * shots].reshape(k, shots, -1).mean(1), dim=-1)
        logits = head.log_scale.exp() * Z[k * shots :] @ protos.T
        loss = F.cross_entropy(logits, torch.tensor(q_lab))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if val and ep % HEAD_EVAL_EVERY == 0:
            acc = val_accuracy()
            if acc > best:
                best, best_ep, best_state = acc, ep, copy.deepcopy(head.state_dict())
    if val:
        head.load_state_dict(best_state)
        return head.eval(), best_ep
    return head.eval(), episodes


def to_tensor(img: Image.Image) -> torch.Tensor:
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def finetune_resnet(
    state: dict,
    rcfg,
    images: list[Image.Image],
    y: np.ndarray,
    support: np.ndarray,
    query: np.ndarray,
    k: int,
    device: torch.device,
    seed: int,
) -> np.ndarray:

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    backbone = ResNetModel(rcfg)
    backbone.load_state_dict(state)
    fc = nn.Linear(rcfg.hidden_sizes[-1], k)
    backbone.to(device)
    fc.to(device)
    opt = torch.optim.AdamW(
        [
            {"params": backbone.parameters(), "lr": CONV_LR_BACKBONE},
            {"params": fc.parameters(), "lr": CONV_LR_HEAD},
        ],
        weight_decay=1e-4,
    )
    cuda = device.type == "cuda"
    backbone.train()
    for m in (
        backbone.modules()
    ):
        # keep ImageNet BatchNorm statistics. tiny batches give unuseful batch norm calculations
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
    for _ in range(CONV_STEPS):

        # training mode
        batch = rng.choice(support, CONV_BATCH, replace=True)
        xs = []
        for i in batch:
            # Mild augmentation that keeps small defects in view: crop 85-100% of the side,
            # rotate +-10 degrees, jitter brightness and contrast. No flips (metal_nut has
            # a "flip" defect type).
            img = images[i]
            w = img.size[0]
            c = int(w * rng.uniform(0.85, 1.0))
            x0, y0 = rng.integers(0, w - c + 1, size=2)
            img = img.crop((x0, y0, x0 + c, y0 + c)).rotate(
                rng.uniform(-10, 10), resample=Image.Resampling.BILINEAR
            )
            img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.9, 1.1))
            img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.9, 1.1))
            xs.append(
                to_tensor(img.resize((CONV_SIZE, CONV_SIZE), Image.Resampling.BILINEAR))
            )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cuda):
            logits = fc(
                backbone(pixel_values=torch.stack(xs).to(device)).pooler_output.flatten(
                    1
                )
            )
            loss = F.cross_entropy(logits, torch.from_numpy(y[batch]).to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()

    # Evaluation mode
    backbone.eval()
    preds = []
    with (
        torch.inference_mode(),
        torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cuda),
    ):
        for s in range(0, len(query), 32):
            x = torch.stack(
                [
                    to_tensor(
                        images[i].resize(
                            (CONV_SIZE, CONV_SIZE), Image.Resampling.BILINEAR
                        )
                    )
                    for i in query[s : s + 32]
                ]
            ).to(device)
            preds.append(
                fc(backbone(pixel_values=x).pooler_output.flatten(1))
                .argmax(1)
                .cpu()
                .numpy()
            )
    return np.concatenate(preds)


def run(
    methods, categories, results_dir: Path = RESULTS_DIR, force: bool = False
) -> None:
    torch.set_num_threads(
        4
    )  # the head's matrices are small; more threads only add overhead
    out_dir = Path(results_dir) / "few_shot"
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {}

    # For each category, we load the descriptors at the given seed
    for cat in CATEGORIES:
        d = np.load(
            Path(results_dir) / "descriptors" / f"{cat}_seed{DESCRIPTOR_SEED}.npz"
        )
        types, y = np.unique(d["defect_type"], return_inverse=True)
        if len(types) > 1:  # toothbrush has one defect type
            data[cat] = dict(
                X=d["X"].astype(np.float32),
                X_raw=d["X_raw"].astype(np.float32),
                y=y,
                types=types.tolist(),
                paths=[str(p) for p in d["path"]],
            )
    test_cats = [c for c in categories if c in data]

    # For each method, we output a csv detailing accuracy of method based on
    # number of shots, which draw occurred, and the ARI
    for method in methods:
        path = out_dir / f"{method}.csv"
        if path.exists() and not force:
            print(f"{method}: cached ({path})")
            continue
        print(f"\n{method}: {len(test_cats)} categories, shots {list(SHOTS)}")

        if method == "resnet":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            pretrained = ResNetModel.from_pretrained(model_dir(RESNET_ID))
            state = {k: v.clone() for k, v in pretrained.state_dict().items()}
            rcfg = pretrained.config
            del pretrained

        rows = []
        for cat in test_cats:
            c = data[cat]
            k = len(c["types"])
            t0 = time.time()
            note = ""

            # proto-head method
            if method in ("head", "head_fixed"):
                others = [n for n in data if n != cat]
                if method == "head":
                    # Leave cat out; choose the number of episodes on 3 of the other categories,
                    # then retrain on all of them.
                    rng = np.random.default_rng(CATEGORIES.index(cat))
                    val = set(
                        rng.choice(others, HEAD_VAL_CATEGORIES, replace=False).tolist()
                    )
                    _, episodes = train_head(
                        [data[n] for n in others if n not in val],
                        HEAD_EPISODES,
                        [data[n] for n in sorted(val)],
                    )
                    head, _ = train_head([data[n] for n in others], episodes)
                else:
                    head, episodes = train_head(
                        [data[n] for n in others], HEAD_EPISODES
                    )
                with torch.no_grad():
                    Z = head(torch.from_numpy(c["X"])).numpy()
                note = f" ({episodes} training episodes)"

            # resnet50 method
            elif method == "resnet":
                side = (
                    int(CONV_SIZE / 0.85) + 1
                )  # so the smallest crop is still >= CONV_SIZE
                images = []
                for p in c["paths"]:
                    with Image.open(p) as im:
                        images.append(
                            im.convert("RGB").resize(
                                (side, side), Image.Resampling.BICUBIC
                            )
                        )

            # prototypes and cossine similarities
            else:
                Z = c["X_raw"] if method == "prototype_raw" else c["X"]


            for shots in SHOTS:
                draws = make_draws(
                    c["y"], shots, N_DRAWS, (CATEGORIES.index(cat), shots)
                )
                for i, sup in enumerate(
                    draws[:CONV_DRAWS] if method == "resnet" else draws
                ):
                    q = np.setdiff1d(np.arange(len(c["y"])), sup)
                    if method == "resnet":
                        pred = finetune_resnet(
                            state,
                            rcfg,
                            images,
                            c["y"],
                            sup,
                            q,
                            k,
                            device,
                            seed=1000 * shots + i,
                        )
                    else:
                        pred = prototype_predict(Z[sup], c["y"][sup], Z[q], k)
                    yq = c["y"][q]
                    rows.append(
                        dict(
                            method=method,
                            category=cat,
                            k=k,
                            shots=shots,
                            draw=i,
                            accuracy=round(float((yq == pred).mean()), 4),
                            macro_f1=round(
                                float(f1_score(yq, pred, average="macro")), 4
                            ),
                            ari=round(float(adjusted_rand_score(yq, pred)), 4),
                            n_query=len(yq),
                        )
                    )
            acc = {
                s: np.mean(
                    [
                        r["accuracy"]
                        for r in rows
                        if r["category"] == cat and r["shots"] == s
                    ]
                )
                for s in SHOTS
            }
            print(
                f"  {method:<13} {cat:<11} "
                + "  ".join(f"{s}-shot {a:.0%}" for s, a in acc.items())
                + f"{note}  ({time.time() - t0:.0f}s)"
            )

        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Few-shot defect-type classification.")
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    ap.add_argument("--force", action="store_true", help="recompute cached results")
    args = ap.parse_args()
    run(args.methods, args.categories, args.results_dir, args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
