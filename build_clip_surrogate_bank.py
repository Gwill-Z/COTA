"""
Build per-layer prototype bank using CLIP surrogate models.
Reuses COCO image selection from build_coco_florence2_offline_bank.py,
but extracts features via open_clip instead of model adapters.

Usage:
  python build_clip_surrogate_bank.py \
    --images_dir /path/to/coco/train2017 \
    --instances_json /path/to/instances_train2017.json \
    --clip_model ViT-B-16 --clip_pretrained openai \
    --out_root artifacts/clip_b16_bank \
    --device cuda:0
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from build_coco_florence2_offline_bank import (
    load_coco_instances,
    maybe_topk_obj_indices,
    select_images_for_category,
)


def extract_clip_patch_tokens(model, pixel_values):
    """Extract patch tokens from open_clip ViT (skip CLS).

    Supports multiple backends:
      - OpenAI CLIP style (has v.conv1, v.class_embedding, v.transformer)
      - EVA-CLIP / SigLIP style (timm-based, has v.trunk)

    Args:
        model: open_clip model
        pixel_values: [1, 3, H, H] normalized tensor
    Returns:
        tokens: [N_patches, D] L2-normalized patch tokens
        grid_hw: (grid_h, grid_w)
    """
    v = model.visual

    # --- Method 1: OpenAI CLIP style (has conv1 + transformer) ---
    if hasattr(v, 'conv1'):
        x = v.conv1(pixel_values)  # [1, D, H, W]
        grid_h, grid_w = x.shape[2], x.shape[3]
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)  # [1, N, D]
        cls_token = v.class_embedding.unsqueeze(0).unsqueeze(0).expand(x.shape[0], -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        x = x + v.positional_embedding
        x = v.ln_pre(x)
        x = v.transformer(x)
        # Skip CLS (index 0), return patch tokens
        patch_tokens = x[0, 1:, :]  # [N, D]
        patch_tokens = F.normalize(patch_tokens.float(), p=2, dim=-1)
        return patch_tokens, (grid_h, grid_w)

    # --- Method 2: timm-based (EVA-CLIP, SigLIP, etc.) ---
    # Use the model's encode_image with output_tokens or forward features directly
    if hasattr(v, 'trunk'):
        trunk = v.trunk
        # timm ViT forward: patch_embed → blocks → norm
        x = trunk.patch_embed(pixel_values)
        grid_h = trunk.patch_embed.grid_size[0]
        grid_w = trunk.patch_embed.grid_size[1]

        # Handle CLS token if present
        has_cls = hasattr(trunk, 'cls_token') and trunk.cls_token is not None
        if has_cls:
            cls_tok = trunk.cls_token.expand(x.shape[0], -1, -1)
            x = torch.cat([cls_tok, x], dim=1)

        # Position embedding
        if hasattr(trunk, 'pos_embed') and trunk.pos_embed is not None:
            x = x + trunk.pos_embed
        if hasattr(trunk, 'pos_drop'):
            x = trunk.pos_drop(x)

        # Transformer blocks (ModuleList — iterate one by one)
        for blk in trunk.blocks:
            x = blk(x)

        # Final norm
        if hasattr(trunk, 'norm') and trunk.norm is not None:
            x = trunk.norm(x)

        # Remove CLS token
        if has_cls:
            patch_tokens = x[0, 1:, :]
        else:
            patch_tokens = x[0, :, :]

        patch_tokens = F.normalize(patch_tokens.float(), p=2, dim=-1)
        return patch_tokens, (grid_h, grid_w)

    # --- Method 3: Fallback - use model.encode_image and try to get intermediate ---
    # Last resort: just run the full visual forward and infer grid from output
    try:
        # Some open_clip models support output_tokens
        out = v(pixel_values)
        if isinstance(out, tuple):
            # (pooled, tokens)
            tokens_out = out[1] if out[1] is not None else out[0]
        else:
            tokens_out = out

        if tokens_out.dim() == 3:
            # [B, N, D] - figure out grid
            n = tokens_out.shape[1]
            gh = int(n ** 0.5)
            gw = n // gh if gh * (n // gh) == n else gh
            patch_tokens = F.normalize(tokens_out[0].float(), p=2, dim=-1)
            return patch_tokens, (gh, gw)
        else:
            raise RuntimeError(f"Cannot extract patch tokens from visual output shape: {tokens_out.shape}")
    except Exception as e:
        raise RuntimeError(
            f"Cannot extract patch tokens from model visual backbone. "
            f"No conv1 (OpenAI-style) or trunk (timm-style) found. Error: {e}"
        )


def compute_token_coords(grid_h, grid_w, proc_h, proc_w):
    """Compute token center coordinates in pixel space."""
    cell_h = proc_h / grid_h
    cell_w = proc_w / grid_w
    cy = (torch.arange(grid_h, dtype=torch.float32) + 0.5) * cell_h
    cx = (torch.arange(grid_w, dtype=torch.float32) + 0.5) * cell_w
    gy, gx = torch.meshgrid(cy, cx, indexing="ij")
    coords = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)  # [N, 2] (x, y)
    return coords.numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser("Build CLIP surrogate prototype bank")
    ap.add_argument("--images_dir", type=str, required=True)
    ap.add_argument("--instances_json", type=str, required=True)
    ap.add_argument("--clip_model", type=str, default="ViT-B-16",
                    help="open_clip model name: ViT-B-16, ViT-B-32, ViT-L-14")
    ap.add_argument("--clip_pretrained", type=str, default="openai",
                    help="Pretrained tag: openai, laion2b_s34b_b79k, etc.")
    ap.add_argument("--surrogate_name", type=str, default="",
                    help="Name for bank directory (default: auto from model name)")
    ap.add_argument("--out_root", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--k_per_class", type=int, default=50)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--min_area_ratio_schedule", type=str, default="0.25,0.20,0.15,0.10,0.07,0.05,0.03")
    args = ap.parse_args()

    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.clip_model, pretrained=args.clip_pretrained, device=args.device
    )
    model.eval().requires_grad_(False)

    # Determine input resolution
    input_res = None
    if hasattr(model.visual, 'image_size'):
        input_res = model.visual.image_size
    elif hasattr(model.visual, 'trunk') and hasattr(model.visual.trunk, 'patch_embed'):
        pe = model.visual.trunk.patch_embed
        if hasattr(pe, 'img_size'):
            input_res = pe.img_size
    if input_res is None:
        # Fallback: infer from preprocess
        input_res = 224
        print(f"[WARN] Cannot determine input resolution, using default {input_res}")
    if isinstance(input_res, (list, tuple)):
        input_res = input_res[0]
    print(f"[INFO] Model input resolution: {input_res}")

    # CLIP normalization
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=args.device).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=args.device).view(1, 3, 1, 1)

    surrogate_name = args.surrogate_name or f"clip_{args.clip_model}_{args.clip_pretrained}".replace("/", "_").replace("-", "_").lower()
    out_root = Path(args.out_root)
    bank_root = out_root / "banks" / surrogate_name / "image_features"
    bank_root.mkdir(parents=True, exist_ok=True)
    meta_root = bank_root / "_meta"
    meta_root.mkdir(parents=True, exist_ok=True)

    images, categories, img_to_anns = load_coco_instances(args.instances_json)
    cat_ids = sorted(categories.keys())
    min_area_ratio_schedule = tuple(float(x) for x in args.min_area_ratio_schedule.split(","))

    # Only "last" layer for CLIP (single layer extraction)
    layer_tag = "last"

    manifest = {
        "model_name": surrogate_name,
        "clip_model": args.clip_model,
        "clip_pretrained": args.clip_pretrained,
        "input_resolution": input_res,
        "images_dir": args.images_dir,
        "instances_json": args.instances_json,
        "k_per_class": args.k_per_class,
        "layer_tags_requested": [layer_tag],
        "bank_structure": "layered",
        "categories": [],
    }

    for cat_id in cat_ids:
        cat_name = categories[cat_id]
        safe_name = cat_name.replace(" ", "_").replace("/", "_")
        class_dir = bank_root / layer_tag / safe_name
        class_dir.mkdir(parents=True, exist_ok=True)

        selected = select_images_for_category(
            cat_id=cat_id,
            images=images,
            img_to_anns=img_to_anns,
            k=args.k_per_class,
            prefer_single_instance=True,
            min_area_ratio_schedule=min_area_ratio_schedule,
            dominance_ratio=1.5,
        )

        sel_meta_dir = meta_root / safe_name
        sel_meta_dir.mkdir(parents=True, exist_ok=True)
        with (sel_meta_dir / "selected.jsonl").open("w", encoding="utf-8") as f:
            for s in selected:
                s2 = dict(s)
                s2["category_id"] = int(cat_id)
                s2["category_name"] = cat_name
                f.write(json.dumps(s2, ensure_ascii=False) + "\n")

        pbar = tqdm(selected, desc=f"[{cat_id:02d}] {cat_name}", ncols=100)
        for s in pbar:
            img_id = int(s["image_id"])
            npz_path = class_dir / f"{img_id:012d}.npz"
            if args.resume and npz_path.exists():
                continue

            img_path = Path(args.images_dir) / s["file_name"]
            if not img_path.exists():
                continue

            try:
                with Image.open(img_path) as img0:
                    img = img0.convert("RGB")

                orig_w, orig_h = img.size
                # Resize to CLIP input resolution
                img_resized = img.resize((input_res, input_res), Image.BICUBIC)
                arr = np.asarray(img_resized, dtype=np.float32) / 255.0
                tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(args.device)
                pixel_values = (tensor - mean) / std

                with torch.inference_mode():
                    tokens, (grid_h, grid_w) = extract_clip_patch_tokens(model, pixel_values)

                tok_np = tokens.cpu().numpy().astype(np.float16)
                token_xy = compute_token_coords(grid_h, grid_w, input_res, input_res)

                # Compute bbox in processed space
                bbox_xyxy = s["bbox_xyxy"]
                sx = input_res / orig_w
                sy = input_res / orig_h
                bbox_proc = [bbox_xyxy[0]*sx, bbox_xyxy[1]*sy, bbox_xyxy[2]*sx, bbox_xyxy[3]*sy]

                # Find tokens inside bbox
                x1, y1, x2, y2 = bbox_proc
                mask = (token_xy[:, 0] >= x1) & (token_xy[:, 0] <= x2) & (token_xy[:, 1] >= y1) & (token_xy[:, 1] <= y2)
                obj_idx = np.where(mask)[0].astype(np.int32)

                payload = {
                    "image_id": np.int64(img_id),
                    "feature_source": "clip_visual",
                    "layer_tag": layer_tag,
                    "layer_index": np.int32(0),
                    "num_layers_available": np.int32(1),
                    "tokens": tok_np,
                    "cls_token": None,
                    "token_xy": token_xy,
                    "grid_hw": np.array([grid_h, grid_w], dtype=np.int32),
                    "proc_hw": np.array([input_res, input_res], dtype=np.int32),
                    "orig_hw": np.array([orig_h, orig_w], dtype=np.int32),
                    "bbox_xyxy_orig": np.array(bbox_xyxy, dtype=np.float32),
                    "bbox_xyxy_proc_est": np.array(bbox_proc, dtype=np.float32),
                    "obj_idx_proc_est": obj_idx if len(obj_idx) > 0 else None,
                    "area_ratio": np.float32(s["area_ratio"]),
                    "num_instances": np.int32(s["num_instances"]),
                }
                np.savez_compressed(npz_path, **payload)

            except Exception as e:
                pbar.write(f"[WARN] failed {img_id}: {repr(e)}")
                continue

        manifest["categories"].append({
            "category_id": int(cat_id),
            "category_name": cat_name,
            "selected_count": len(selected),
        })

    (bank_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Bank saved to: {bank_root}")


if __name__ == "__main__":
    main()
