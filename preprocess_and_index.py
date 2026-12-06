import io
import json
import os
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image, ImageOps

ZIP_PATH = Path("archive.zip")
OUTPUT_DIR = Path("web")
MEMES_DIR = OUTPUT_DIR / "memes"
INDEX_PATH = OUTPUT_DIR / "memes_index.json"

MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"
BATCH_SIZE = 32

EXPRESSION_PROMPTS = {
    "happy": [
        "a reaction meme showing a happy smiling or laughing face",
        "a cheerful, joyful, grinning meme character",
        "a funny meme of someone laughing excitedly",
        "a celebratory happy reaction image",
    ],
    "surprised": [
        "a shocked reaction meme with wide eyes and an open mouth",
        "a surprised, stunned, or startled meme face",
        "a meme expressing disbelief or jaw-dropping shock",
        "a dramatic gasp reaction meme",
    ],
    "angry": [
        "an angry furious reaction meme with a scowl or glare",
        "an irritated, mad, or raging meme character",
        "a frustrated screaming or frowning reaction image",
        "an annoyed aggressive meme face",
    ],
    "sad": [
        "a sad crying reaction meme with tears or heartbreak",
        "a depressed, disappointed, or miserable meme face",
        "a gloomy lonely reaction image",
        "a devastated crying meme character",
    ],
    "skeptical": [
        "a skeptical reaction meme with a raised eyebrow or side-eye",
        "a suspicious, judging, or doubtful meme face",
        "a sarcastic unconvinced reaction image",
        "a meme giving a judgmental side glance",
    ],
    "disgusted": [
        "a disgusted cringing reaction meme",
        "a grossed out, repulsed, or recoiling meme face",
        "a meme showing extreme cringe or ew expression",
        "a grimacing disgusted reaction image",
    ],
    "thinking": [
        "a thinking, pondering, or confused reaction meme",
        "a meme character squinting in confusion or deep thought",
        "a puzzled, questioning, or calculating meme face",
        "a curious confused reaction image",
    ],
    "neutral": [
        "a deadpan blank stare reaction meme",
        "an unimpressed poker face meme with neutral expression",
        "a motionless bored or awkward silent stare meme",
        "an expressionless stoic reaction image",
    ],
}

GESTURE_PROMPTS = {
    "thumbs_up": [
        "a reaction meme giving a thumbs up hand gesture",
        "a person or character holding up a thumb in approval",
        "a thumbs up approval meme",
    ],
    "thumbs_down": [
        "a reaction meme giving a thumbs down hand gesture",
        "a person or character pointing a thumb downward in disapproval",
        "a thumbs down rejection meme",
    ],
    "peace": [
        "a reaction meme making a peace sign or V-sign with two fingers",
        "a person or character holding up two fingers in a victory peace gesture",
        "a peace sign farewell meme",
    ],
    "open_palm": [
        "a reaction meme holding up an open palm hand saying stop or waving",
        "a character raising an open hand toward the camera",
        "a stop hand or waving palm gesture meme",
    ],
    "pointing": [
        "a reaction meme pointing a finger directly at the camera or upward",
        "a person or character pointing an index finger accusingly or knowingly",
        "a finger pointing gesture meme",
    ],
    "fist": [
        "a reaction meme with a clenched fist raised in determination or anger",
        "a character holding a closed fist like success kid or punching",
        "a clenched fist pump gesture meme",
    ],
    "iloveyou": [
        "a reaction meme showing rock-on horns or I-love-you hand sign",
        "a person holding up a hand with pinky and index finger extended",
        "a cool rock-on hand gesture meme",
    ],
    "facepalm": [
        "a facepalm reaction meme with a hand covering the face or forehead",
        "a person or character slapping their forehead in disbelief",
        "a hand on face or head-in-hands exasperation meme",
    ],
}

NO_GESTURE_PROMPTS = [
    "a close-up face reaction meme with no hands visible",
    "a portrait meme showing only a facial expression and no hand gesture",
    "a reaction meme without any prominent hand gesture",
]


def to_rgb_image(img: Image.Image) -> Image.Image:
    """Convert RGBA, LA, or palette images cleanly onto a white RGB background."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return img.convert("RGB")


def extract_frames_for_indexing(raw_bytes: bytes) -> tuple[list[Image.Image], bool]:
    """Return 1 RGB frame for static images, or up to 3 sampled RGB frames for animated GIFs."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        is_animated = getattr(img, "is_animated", False) and getattr(img, "n_frames", 1) > 1
        frames = []
        if is_animated:
            n_frames = img.n_frames
            sample_indices = sorted(set([0, n_frames // 3, (2 * n_frames) // 3]))
            for idx in sample_indices:
                img.seek(idx)
                frames.append(to_rgb_image(img.copy()))
        else:
            img = ImageOps.exif_transpose(img)
            frames.append(to_rgb_image(img))
        return frames, is_animated


@torch.no_grad()
def encode_prompt_groups(model, tokenizer, prompt_dict: dict[str, list[str]], device: str):
    """Average normalized CLIP text embeddings for each class prompt ensemble."""
    labels = list(prompt_dict.keys())
    class_embeddings = []
    for label in labels:
        tokens = tokenizer(prompt_dict[label]).to(device)
        feats = model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        mean_feat = feats.mean(dim=0)
        mean_feat = mean_feat / mean_feat.norm(dim=-1, keepdim=True)
        class_embeddings.append(mean_feat)
    return labels, torch.stack(class_embeddings, dim=0)


def softmax(x: np.ndarray, temp: float = 1.0) -> np.ndarray:
    scaled = (x - np.max(x, axis=-1, keepdims=True)) / temp
    exp_x = np.exp(scaled)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def main():
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Could not find {ZIP_PATH.resolve()}")

    MEMES_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading OpenCLIP {MODEL_NAME} ({PRETRAINED}) on {device}...")
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)

    expr_labels, expr_text_feats = encode_prompt_groups(model, tokenizer, EXPRESSION_PROMPTS, device)
    gest_labels, gest_text_feats = encode_prompt_groups(
        model, tokenizer, {**GESTURE_PROMPTS, "none": NO_GESTURE_PROMPTS}, device
    )

    records = []
    all_image_feats = []

    print(f"Extracting and encoding memes from {ZIP_PATH}...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        members = [
            info for info in sorted(zf.infolist(), key=lambda i: i.filename)
            if not info.is_dir() and os.path.basename(info.filename) and not os.path.basename(info.filename).startswith(".")
        ]

        pending_tensors = []
        pending_meta = []

        def flush_batch():
            if not pending_tensors:
                return
            batch = torch.stack(pending_tensors).to(device)
            with torch.no_grad():
                feats = model.encode_image(batch)
                feats = feats / feats.norm(dim=-1, keepdim=True)
            feats_cpu = feats.cpu()

            cursor = 0
            for meta in pending_meta:
                count = meta["frame_count"]
                avg_feat = feats_cpu[cursor : cursor + count].mean(dim=0)
                avg_feat = avg_feat / avg_feat.norm(dim=-1, keepdim=True)
                all_image_feats.append(avg_feat)
                records.append({
                    "id": meta["id"],
                    "file": meta["file"],
                    "is_animated": meta["is_animated"],
                })
                cursor += count

            pending_tensors.clear()
            pending_meta.clear()

        for info in members:
            filename = os.path.basename(info.filename)
            raw_bytes = zf.read(info.filename)

            # Save original bytes so GIF animation and PNG alpha display cleanly in browser
            out_path = MEMES_DIR / filename
            out_path.write_bytes(raw_bytes)

            frames, is_animated = extract_frames_for_indexing(raw_bytes)
            for frame in frames:
                pending_tensors.append(preprocess(frame))

            pending_meta.append({
                "id": Path(filename).stem,
                "file": f"memes/{filename}",
                "is_animated": is_animated,
                "frame_count": len(frames),
            })

            if len(pending_tensors) >= BATCH_SIZE:
                flush_batch()
                print(f"  Encoded {len(records)}/{len(members)} memes...")

        flush_batch()

    image_matrix = torch.stack(all_image_feats, dim=0).to(device)  # (N, D)

    # 1. Calibrate expressions via column-wise z-scoring so all 8 classes stay balanced
    raw_expr_sim = (image_matrix @ expr_text_feats.T).cpu().numpy()
    expr_z = (raw_expr_sim - raw_expr_sim.mean(axis=0, keepdims=True)) / (
        raw_expr_sim.std(axis=0, keepdims=True) + 1e-6
    )
    expr_probs = softmax(expr_z, temp=1.15)

    # 2. Score hand gestures relative to the "none" anchor + dataset z-score
    raw_gest_sim = (image_matrix @ gest_text_feats.T).cpu().numpy()
    none_col = gest_labels.index("none")
    pure_gest_labels = [g for g in gest_labels if g != "none"]
    pure_gest_sim = np.delete(raw_gest_sim, none_col, axis=1)
    none_sim = raw_gest_sim[:, none_col : none_col + 1]

    gest_margin = pure_gest_sim - none_sim
    gest_z = (pure_gest_sim - pure_gest_sim.mean(axis=0, keepdims=True)) / (
        pure_gest_sim.std(axis=0, keepdims=True) + 1e-6
    )
    # Combined gesture signal: high when both above "no hand" anchor and distinct in dataset
    gest_combined = 0.55 * gest_z + 0.45 * (gest_margin * 18.0)

    expr_counts = Counter()
    gest_counts = Counter()

    for i, rec in enumerate(records):
        expr_map = {label: round(float(expr_probs[i, j]), 4) for j, label in enumerate(expr_labels)}
        top_expr = expr_labels[int(np.argmax(expr_probs[i]))]
        expr_counts[top_expr] += 1

        best_g_idx = int(np.argmax(gest_combined[i]))
        best_g_z = float(gest_z[i, best_g_idx])
        best_g_margin = float(gest_margin[i, best_g_idx])

        # Only tag a gesture when the image strongly exhibits that hand pose
        if best_g_z >= 1.15 and best_g_margin >= -0.015:
            gesture = pure_gest_labels[best_g_idx]
            gesture_score = round(float(1.0 / (1.0 + np.exp(-(gest_combined[i, best_g_idx] - 0.8)))), 4)
        else:
            gesture = "none"
            gesture_score = 0.0

        gest_counts[gesture] += 1

        rec["expressions"] = expr_map
        rec["top_expression"] = top_expr
        rec["gesture"] = gesture
        rec["gesture_score"] = gesture_score

    payload = {
        "expression_labels": expr_labels,
        "gesture_labels": pure_gest_labels,
        "total_memes": len(records),
        "memes": records,
    }
    INDEX_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nSaved {len(records)} indexed memes to {INDEX_PATH}")
    print("Expression distribution:", dict(expr_counts.most_common()))
    print("Gesture distribution:", dict(gest_counts.most_common()))


if __name__ == "__main__":
    main()