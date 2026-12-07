"""
check_model.py: Download DINOv3 and ResNet-50 into models/ and load DINOv3.

DINOv3 is gated: accept its licence on Hugging Face and run `hf auth login` first.

    uv run scripts/check_model.py
"""

import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModel

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
DINOV3_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"
RESNET_ID = "microsoft/resnet-50"  # ImageNet-1k
# Both models normalise inputs with the ImageNet statistics.
IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225))[:, None, None]


def model_dir(model_id: str) -> Path:
    """
    Local folder of a Hugging Face model for download on first use.
    """
    path = MODELS_DIR / model_id.split("/")[-1]
    if not (path / "config.json").is_file():
        print(f"Downloading {model_id} -> {path}")
        snapshot_download(
            repo_id=model_id,
            local_dir=path,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.md"],
        )
    return path


def load_dinov3():
    """
    Frozen DINOv3 in eval mode on the GPU, if there is one.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return (
        AutoModel.from_pretrained(model_dir(DINOV3_ID))
        .to(device)
        .eval()
        .requires_grad_(False)
    )


def main() -> int:
    model_dir(RESNET_ID)
    model = load_dinov3()
    c = model.config
    n = sum(p.numel() for p in model.parameters())
    print(
        f"{DINOV3_ID} on {next(model.parameters()).device}: {n / 1e6:.1f} M parameters, "
        f"{c.num_hidden_layers} layers, feature dim {c.hidden_size}, patch size {c.patch_size}, "
        f"{c.num_register_tokens} register tokens"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
