"""EfficientNet-B0 emotion inference matching Model_Building.ipynb."""

import os
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = BASE_DIR / "backend" / "models" / "best_b0.pt"
LABELS = ["Angry", "Fear", "Happy", "Sad", "Suprise"]
IMAGE_SIZE = 100
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_checkpoint() -> Path:
    """Use a local checkpoint, or download one from a configured HF model repo."""
    configured_path = os.getenv("EMOTION_MODEL_PATH")
    if configured_path:
        path = Path(configured_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"EMOTION_MODEL_PATH does not exist: {path}")
        return path

    repo_id = os.getenv("EMOTION_MODEL_REPO")
    if repo_id:
        from huggingface_hub import hf_hub_download

        filename = os.getenv("EMOTION_MODEL_FILENAME", "best_b0.pt")
        return Path(hf_hub_download(repo_id=repo_id, filename=filename))

    if DEFAULT_CHECKPOINT.is_file():
        return DEFAULT_CHECKPOINT
    raise FileNotFoundError(
        "No emotion checkpoint found. Put best_b0.pt in backend/models/, set "
        "EMOTION_MODEL_PATH, or configure EMOTION_MODEL_REPO (and optionally "
        "EMOTION_MODEL_FILENAME) for Hugging Face Hub."
    )


def _load_checkpoint(path: Path):
    """Load a state_dict checkpoint or a serialized nn.Module."""
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as safe_error:
        # Older full-module checkpoints require pickle. Only enable this for a
        # locally supplied, trusted artifact; downloaded Hub checkpoints should
        # preferably be state_dict files.
        if os.getenv("EMOTION_ALLOW_PICKLE_MODEL") != "1":
            raise RuntimeError(
                f"Could not safely load checkpoint {path}. Expected a state_dict "
                "checkpoint. For a trusted full-model file, set "
                "EMOTION_ALLOW_PICKLE_MODEL=1."
            ) from safe_error
        payload = torch.load(path, map_location="cpu", weights_only=False)

    if isinstance(payload, torch.nn.Module):
        return payload, {}

    if not isinstance(payload, dict):
        raise TypeError("Checkpoint must be a state_dict or a checkpoint dictionary")

    metadata = payload
    state_dict = payload.get("state_dict", payload.get("model_state_dict", payload))
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Checkpoint does not contain a usable state_dict")
    # DataParallel checkpoints often prefix each key with 'module.'.
    if all(key.startswith("module.") for key in state_dict):
        state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}

    labels = metadata.get("labels")
    if labels is not None and list(labels) != LABELS:
        raise ValueError(f"Checkpoint labels {list(labels)} do not match notebook order {LABELS}")
    architecture = metadata.get("model_name", metadata.get("architecture"))
    if architecture and architecture not in {"efficientnet_b0", "tf_efficientnet_b0"}:
        raise ValueError(f"Expected EfficientNet-B0 checkpoint, got {architecture!r}")
    image_size = metadata.get("img_size")
    if image_size is not None and int(image_size) != IMAGE_SIZE:
        raise ValueError(f"Checkpoint image size {image_size} does not match notebook size {IMAGE_SIZE}")
    mean = metadata.get("normalize_mean")
    std = metadata.get("normalize_std")
    if mean is not None and not np.allclose(mean, NORMALIZE_MEAN):
        raise ValueError("Checkpoint normalization mean differs from the training notebook")
    if std is not None and not np.allclose(std, NORMALIZE_STD):
        raise ValueError("Checkpoint normalization std differs from the training notebook")

    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=len(LABELS))
    model.load_state_dict(state_dict, strict=True)
    return model, metadata


CHECKPOINT_PATH = _resolve_checkpoint()
model, _checkpoint_metadata = _load_checkpoint(CHECKPOINT_PATH)
model.to(DEVICE).eval()
print(f"Loaded EfficientNet-B0 checkpoint: {CHECKPOINT_PATH} ({DEVICE})")


def preprocess_face(face_img: np.ndarray) -> torch.Tensor:
    """Resize and normalize exactly as the notebook's validation transform."""
    if face_img is None or face_img.size == 0:
        raise ValueError("Face crop is empty")
    img = cv2.resize(face_img, (IMAGE_SIZE, IMAGE_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - np.asarray(NORMALIZE_MEAN, dtype=np.float32)) / np.asarray(
        NORMALIZE_STD, dtype=np.float32
    )
    tensor = torch.from_numpy(np.transpose(img, (2, 0, 1))).unsqueeze(0)
    return tensor.to(DEVICE)


def classify_face(face_img: np.ndarray) -> dict:
    tensor = preprocess_face(face_img)
    with torch.inference_mode():
        probs = F.softmax(model(tensor), dim=1)
        score, index = torch.max(probs, dim=1)
    return {"label": LABELS[index.item()], "score": float(score.item())}
