"""Benchmark the emotion classifier: model size, batch sizes, baselines, accuracy.

Run from the project root so the ``backend`` package is importable:

    python -m backend.benchmark                 # full run (uses all 11,762 val images)
    python -m backend.benchmark --skip-accuracy # size + latency only (fast)

Everything is measured on the machine it runs on; numbers in README.md were
produced with this script on CPU. The accuracy section re-creates the exact
validation split used by Model_Building.ipynb (ImageFolder on ``Clean_Data``,
``torch.utils.data.random_split`` with seed 42, 20% validation).
"""

from __future__ import annotations

import argparse
import platform
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from PIL import Image
from torchvision import datasets, transforms

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

CKPT_PATH = BASE_DIR / "backend" / "models" / "best_b0.pt"
PROTOTXT = BASE_DIR / "backend" / "models" / "deploy.prototxt"
CAFFEMODEL = BASE_DIR / "backend" / "models" / "res10_300x300_ssd_iter_140000.caffemodel"
DATA_ROOT = BASE_DIR / "Clean_Data"
RAW_ROOT = BASE_DIR / "Data"

LABELS = ["Angry", "Fear", "Happy", "Sad", "Suprise"]
IMAGE_SIZE = 100
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)
SEED = 42
VAL_RATIO = 0.20

# Alternative backbones compared for size/speed (weights are random: latency and
# parameter count are architecture properties, but their accuracy is unknown).
ALTERNATIVES = ["mobilenetv3_small_100", "resnet18"]


def params_of(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def mb(num_bytes: float) -> str:
    return f"{num_bytes / 1e6:.1f} MB"


def build_model(name: str) -> torch.nn.Module:
    return timm.create_model(name, pretrained=False, num_classes=len(LABELS))


def load_trained() -> torch.nn.Module:
    payload = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    state_dict = payload.get("state_dict", payload.get("model_state_dict", payload))
    model = build_model("efficientnet_b0")
    model.load_state_dict(state_dict, strict=True)
    return model.eval()


def measure_latency(
    model: torch.nn.Module,
    batch_sizes: tuple[int, ...],
    warmup: int = 3,
    repeats: dict[int, int] | None = None,
    rounds: int = 3,
) -> list[dict]:
    """Latency per batch for each batch size.

    Each batch size is measured in several rounds; the round median closest to the
    best is reported, so background load on a shared CPU can only add time.
    """
    repeats = repeats or {1: 40, 8: 25, 16: 25, 32: 20, 64: 15}
    rows = []
    with torch.inference_mode():
        for batch_size in batch_sizes:
            x = torch.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE)
            for _ in range(warmup):
                model(x)
            round_medians = []
            for _ in range(rounds):
                timings = []
                for _ in range(repeats.get(batch_size, 10)):
                    start = time.perf_counter()
                    model(x)
                    timings.append(time.perf_counter() - start)
                round_medians.append(statistics.median(timings))
            median_s = min(round_medians)
            rows.append(
                {
                    "batch_size": batch_size,
                    "latency_ms": median_s * 1000,
                    "per_image_ms": median_s * 1000 / batch_size,
                    "throughput": batch_size / median_s,
                }
            )
    return rows


def make_hog() -> cv2.HOGDescriptor:
    # 100x100 window, 20x20 blocks, 10x10 stride, 10x10 cells, 9 orientations.
    return cv2.HOGDescriptor((IMAGE_SIZE, IMAGE_SIZE), (20, 20), (10, 10), (10, 10), 9)


def hog_feature(hog: cv2.HOGDescriptor, gray: np.ndarray) -> np.ndarray:
    feat = hog.compute(gray).ravel().astype(np.float32)
    norm = np.linalg.norm(feat)
    return feat / norm if norm > 0 else feat


def stratified_sample(indices: list[int], targets: list[int], total: int) -> list[int]:
    """Pick up to `total` train indices, evenly spread over the classes."""
    per_class: dict[int, list[int]] = {}
    for index in indices:
        per_class.setdefault(int(targets[index]), []).append(index)
    quota = max(1, total // max(1, len(per_class)))
    picked: list[int] = []
    for cls in sorted(per_class):
        picked.extend(per_class[cls][:quota])
    return picked


def macro_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> dict:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
    rec = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    support = cm.sum(axis=1)
    return {
        "accuracy": float(tp.sum() / cm.sum()),
        "precision": float(prec.mean()),
        "recall": float(rec.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float((f1 * support).sum() / max(1, support.sum())),
        "per_class": [
            {
                "label": LABELS[index],
                "precision": float(prec[index]),
                "recall": float(rec[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index in range(n_classes)
        ],
        "confusion_matrix": cm.tolist(),
    }


def accuracy_section(model: torch.nn.Module, max_val: int | None, baseline_train: int) -> dict:
    tf_val = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
        ]
    )
    full = datasets.ImageFolder(root=str(DATA_ROOT))
    targets = [int(t) for t in full.targets]

    generator = torch.Generator().manual_seed(SEED)
    n_val = int(len(full) * VAL_RATIO)
    n_train = len(full) - n_val
    perm = torch.randperm(len(full), generator=generator).tolist()
    train_idx, val_idx = perm[:n_train], perm[n_train:]
    if max_val:
        val_idx = val_idx[:max_val]

    hog = make_hog()

    # --- HOG + nearest-centroid baseline, trained on a sample of the train split.
    sample_idx = stratified_sample(train_idx, targets, baseline_train)
    sums = np.zeros((len(LABELS), 2916), dtype=np.float32)
    counts = np.zeros(len(LABELS), dtype=np.int64)
    start = time.perf_counter()
    for index in sample_idx:
        image = Image.open(full.samples[index][0]).convert("RGB").resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR
        )
        gray = np.asarray(image.convert("L"))
        cls = targets[index]
        sums[cls] += hog_feature(hog, gray)
        counts[cls] += 1
    centroids = sums / np.maximum(counts, 1)[:, None]
    baseline_train_s = time.perf_counter() - start

    class_prior = np.bincount([targets[i] for i in train_idx], minlength=len(LABELS))
    majority_class = int(np.argmax(class_prior))

    # --- One pass over the validation files: CNN predictions + HOG features.
    y_true: list[int] = []
    cnn_pred: list[int] = []
    hog_pred: list[int] = []
    cnn_time = 0.0
    chunk_size = 32
    with torch.inference_mode():
        for offset in range(0, len(val_idx), chunk_size):
            chunk = val_idx[offset : offset + chunk_size]
            batch_tensors = []
            batch_gray = []
            for index in chunk:
                image = Image.open(full.samples[index][0]).convert("RGB")
                batch_tensors.append(tf_val(image))
                resized = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
                batch_gray.append(np.asarray(resized.convert("L")))
                y_true.append(targets[index])
            batch = torch.stack(batch_tensors)
            start = time.perf_counter()
            logits = model(batch)
            cnn_time += time.perf_counter() - start
            cnn_pred.extend(logits.argmax(dim=1).tolist())

            feats = np.stack([hog_feature(hog, gray) for gray in batch_gray])
            # cosine-equivalent nearest centroid on L2-normalised features
            sims = feats @ centroids.T
            hog_pred.extend(sims.argmax(axis=1).tolist())

            done = min(offset + chunk_size, len(val_idx))
            if done % 2048 < chunk_size:
                print(f"  evaluated {done}/{len(val_idx)} val images...", flush=True)

    y_true_arr = np.asarray(y_true)
    cnn_arr = np.asarray(cnn_pred)
    hog_arr = np.asarray(hog_pred)
    majority_arr = np.full_like(y_true_arr, majority_class)

    return {
        "val_images": int(len(y_true_arr)),
        "train_images": int(n_train),
        "baseline_train_images": int(len(sample_idx)),
        "baseline_train_seconds": baseline_train_s,
        "cnn_forward_ms_per_image": cnn_time / max(1, len(y_true_arr)) * 1000,
        "efficientnet_b0": macro_metrics(y_true_arr, cnn_arr, len(LABELS)),
        "hog_centroid": macro_metrics(y_true_arr, hog_arr, len(LABELS)),
        "majority": macro_metrics(y_true_arr, majority_arr, len(LABELS)),
        "majority_label": LABELS[majority_class],
        "checkpoint_val_f1": None,
    }


def pipeline_latency(images: int = 20) -> dict:
    """End-to-end cost of what POST /predict does: decode + detect + classify."""
    from backend.dnn.dnn_face import detect_faces, load_dnn
    from backend.model_infer import classify_face

    # Prefer Clean_Data: those images were filtered so a face is actually present,
    # which is the path that also runs the classifier.
    roots = [DATA_ROOT, RAW_ROOT]
    for root in roots:
        files = []
        if root.is_dir():
            files = sorted(
                p for p in root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            )
        if files:
            break
    if not files:
        return {"skipped": "no images found in Clean_Data/ or Data/"}

    step = max(1, len(files) // max(1, images * 4))
    files = files[::step][: images * 4]
    detector = load_dnn(PROTOTXT, CAFFEMODEL)

    decode_ms, detect_ms, classify_ms, total_ms = [], [], [], []
    detected = 0
    warm = True
    for path in files:
        data = np.fromfile(str(path), dtype=np.uint8)
        start = time.perf_counter()
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        decode_ms.append((time.perf_counter() - start) * 1000)
        if frame is None:
            continue
        start = time.perf_counter()
        boxes = detect_faces(frame, detector, conf_thr=0.5)
        detect_ms.append((time.perf_counter() - start) * 1000)
        if not boxes:
            continue
        x1, y1, x2, y2, _ = boxes[0]
        h, w = frame.shape[:2]
        crop = frame[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
        if crop.size == 0:
            continue
        start = time.perf_counter()
        classify_face(crop)
        elapsed = (time.perf_counter() - start) * 1000
        if warm:  # first call includes one-off lazy initialisation
            warm = False
            continue
        classify_ms.append(elapsed)
        total_ms.append(decode_ms[-1] + detect_ms[-1] + elapsed)
        detected += 1
        if detected >= images:
            break

    def med(values: list[float]) -> float:
        return statistics.median(values) if values else 0.0

    return {
        "images": detected,
        "images_with_face": detected,
        "decode_ms": med(decode_ms),
        "detect_ms": med(detect_ms),
        "classify_ms": med(classify_ms),
        "total_ms": med(total_ms),
    }


def fmt_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=torch.get_num_threads())
    parser.add_argument("--skip-accuracy", action="store_true")
    parser.add_argument("--skip-pipeline", action="store_true")
    parser.add_argument("--max-val", type=int, default=None, help="limit validation images")
    parser.add_argument("--baseline-train", type=int, default=3000, help="HOG baseline train images")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)

    print(f"Python {platform.python_version()} | torch {torch.__version__} | timm {timm.__version__}")
    print(f"CPU {platform.processor() or platform.machine()} | threads {args.threads}")
    print(f"Checkpoint {CKPT_PATH.name}: {mb(CKPT_PATH.stat().st_size)}")
    print()

    model = load_trained()

    # --- 1. Model size -------------------------------------------------------
    print("## Model size")
    print(fmt_row(["Model", "Params", "Weights (fp32)"]))
    print(fmt_row(["---", "---:", "---:"]))
    size_rows = []
    for name in ["efficientnet_b0", *ALTERNATIVES]:
        net = model if name == "efficientnet_b0" else build_model(name)
        count = params_of(net)
        size_rows.append({"model": name, "params": count, "fp32_mb": count * 4 / 1e6})
        print(fmt_row([name, f"{count / 1e6:.2f} M", mb(count * 4)]))
    print()

    # --- 2. Batch size sweep -------------------------------------------------
    print("## Batch size (EfficientNet-B0, trained checkpoint)")
    print(fmt_row(["Batch", "Latency/batch", "Latency/image", "Throughput"]))
    print(fmt_row(["---:", "---:", "---:", "---:"]))
    sweep = measure_latency(model, (1, 8, 16, 32, 64))
    for row in sweep:
        print(
            fmt_row(
                [
                    str(row["batch_size"]),
                    f"{row['latency_ms']:.1f} ms",
                    f"{row['per_image_ms']:.2f} ms",
                    f"{row['throughput']:.0f} img/s",
                ]
            )
        )
    print()

    # --- 3. Architecture comparison ------------------------------------------
    print("## Architecture comparison (batch 32, CPU)")
    print(fmt_row(["Model", "Params", "Weights (fp32)", "Latency/batch", "Throughput"]))
    print(fmt_row(["---", "---:", "---:", "---:", "---:"]))
    compare_rows = []
    for name in ["efficientnet_b0", *ALTERNATIVES]:
        net = model if name == "efficientnet_b0" else build_model(name).eval()
        row = measure_latency(net, (32,), repeats={32: 20})[0]
        count = params_of(net)
        compare_rows.append({"model": name, **row})
        print(
            fmt_row(
                [
                    name,
                    f"{count / 1e6:.2f} M",
                    mb(count * 4),
                    f"{row['latency_ms']:.1f} ms",
                    f"{row['throughput']:.0f} img/s",
                ]
            )
        )
    print("\n(efficientnet_b0 uses the trained checkpoint; alternatives use random weights,")
    print(" so their speed/size is representative but their accuracy is not measured.)\n")

    # --- 4. End-to-end pipeline ---------------------------------------------
    pipeline = {}
    if not args.skip_pipeline and PROTOTXT.is_file() and CAFFEMODEL.is_file():
        print("## End-to-end /predict latency (decode + face detect + classify)")
        pipeline = pipeline_latency()
        if "skipped" not in pipeline:
            print(
                f"{pipeline['images']} images, {pipeline['images_with_face']} with a detected face\n"
                f"decode {pipeline['decode_ms']:.1f} ms | detect {pipeline['detect_ms']:.1f} ms | "
                f"classify {pipeline['classify_ms']:.1f} ms | total {pipeline['total_ms']:.1f} ms\n"
            )
        else:
            print(f"skipped: {pipeline['skipped']}\n")

    # --- 5. Accuracy vs baselines -------------------------------------------
    if not args.skip_accuracy:
        print(f"## Accuracy on the notebook validation split (seed {SEED}, 20%)")
        result = accuracy_section(model, args.max_val, args.baseline_train)
        print(fmt_row(["Method", "Accuracy", "Macro precision", "Macro recall", "Macro F1"]))
        print(fmt_row(["---", "---:", "---:", "---:", "---:"]))
        for key, label in [
            ("efficientnet_b0", "EfficientNet-B0 (trained)"),
            ("hog_centroid", f"HOG + nearest centroid ({result['baseline_train_images']} train imgs)"),
            ("majority", f"Majority class ({result['majority_label']})"),
        ]:
            m = result[key]
            print(
                fmt_row(
                    [
                        label,
                        f"{m['accuracy'] * 100:.2f}%",
                        f"{m['precision'] * 100:.2f}%",
                        f"{m['recall'] * 100:.2f}%",
                        f"{m['macro_f1'] * 100:.2f}%",
                    ]
                )
            )
        print(
            f"\nValidation images: {result['val_images']}, train images: {result['train_images']}, "
            f"CNN forward: {result['cnn_forward_ms_per_image']:.2f} ms/image, "
            f"HOG baseline trained in {result['baseline_train_seconds']:.1f} s.\n"
        )
        best = result["efficientnet_b0"]
        print("\nPer-class metrics (EfficientNet-B0):")
        print(fmt_row(["Class", "Support", "Precision", "Recall", "F1"]))
        print(fmt_row(["---", "---:", "---:", "---:", "---:"]))
        for row in best["per_class"]:
            print(
                fmt_row(
                    [
                        row["label"],
                        str(row["support"]),
                        f"{row['precision'] * 100:.2f}%",
                        f"{row['recall'] * 100:.2f}%",
                        f"{row['f1'] * 100:.2f}%",
                    ]
                )
            )
        print(
            fmt_row(
                [
                    "**macro avg**",
                    str(sum(r["support"] for r in best["per_class"])),
                    f"{best['precision'] * 100:.2f}%",
                    f"{best['recall'] * 100:.2f}%",
                    f"{best['macro_f1'] * 100:.2f}%",
                ]
            )
        )
        print(f"\nWeighted F1: {best['weighted_f1'] * 100:.2f}%")
        print()

        print("EfficientNet-B0 confusion matrix (rows = true, cols = predicted, "
              f"order {LABELS}):")
        for label, row in zip(LABELS, result["efficientnet_b0"]["confusion_matrix"]):
            print(f"  {label:<8} {row}")
        print()


if __name__ == "__main__":
    main()
