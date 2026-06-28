import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch


# -----------------------------
# COCO parsing & selection
# -----------------------------
def load_coco_instances(instances_json: str):
    with open(instances_json, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = {img["id"]: img for img in coco["images"]}
    categories = {cat["id"]: cat["name"] for cat in coco["categories"]}

    img_to_anns: Dict[int, List[dict]] = {}
    for ann in coco["annotations"]:
        img_to_anns.setdefault(ann["image_id"], []).append(ann)

    return images, categories, img_to_anns


def xywh_to_xyxy(bbox_xywh: List[float]) -> Tuple[float, float, float, float]:
    x, y, w, h = bbox_xywh
    return x, y, x + w, y + h


def select_images_for_category(
    cat_id: int,
    images: Dict[int, dict],
    img_to_anns: Dict[int, List[dict]],
    k: int = 50,
    prefer_single_instance: bool = True,
    min_area_ratio_schedule: Tuple[float, ...] = (0.25, 0.20, 0.15, 0.10, 0.07, 0.05, 0.03),
    dominance_ratio: float = 1.5,
) -> List[dict]:
    candidates = []

    for img_id, anns in img_to_anns.items():
        if img_id not in images:
            continue

        anns_nc = [a for a in anns if int(a.get("iscrowd", 0)) == 0]
        if len(anns_nc) == 0:
            continue

        cat_ids_in_img = {int(a["category_id"]) for a in anns_nc}
        if cat_ids_in_img != {cat_id}:
            continue

        areas = [float(a.get("area", 0.0)) for a in anns_nc]
        if max(areas) <= 0:
            continue

        idx_max = int(np.argmax(areas))
        ann_main = anns_nc[idx_max]

        single_instance = (len(anns_nc) == 1) if prefer_single_instance else True

        if len(anns_nc) >= 2:
            areas_sorted = sorted(areas, reverse=True)
            if areas_sorted[1] > 1e-6:
                dom = areas_sorted[0] / areas_sorted[1]
                dominant = dom >= dominance_ratio
            else:
                dominant = True
        else:
            dominant = True

        img_info = images[img_id]
        img_w, img_h = int(img_info["width"]), int(img_info["height"])
        img_area = float(img_w * img_h)
        area_ratio = float(ann_main.get("area", 0.0)) / max(img_area, 1.0)
        bbox_xyxy = xywh_to_xyxy(ann_main["bbox"])

        candidates.append(
            {
                "image_id": int(img_id),
                "file_name": img_info["file_name"],
                "orig_w": img_w,
                "orig_h": img_h,
                "bbox_xyxy": [float(b) for b in bbox_xyxy],
                "area_ratio": area_ratio,
                "num_instances": len(anns_nc),
                "single_instance": single_instance,
                "dominant": dominant,
            }
        )

    candidates.sort(
        key=lambda x: (
            int(x["single_instance"]),
            int(x["dominant"]),
            float(x["area_ratio"]),
        ),
        reverse=True,
    )

    selected = []
    used = set()

    for thr in min_area_ratio_schedule:
        for c in candidates:
            if c["image_id"] in used:
                continue
            if c["area_ratio"] < thr:
                continue
            selected.append(c)
            used.add(c["image_id"])
            if len(selected) >= k:
                return selected

    for c in candidates:
        if c["image_id"] in used:
            continue
        selected.append(c)
        used.add(c["image_id"])
        if len(selected) >= k:
            break

    return selected


# -----------------------------
# Florence encode helpers
# -----------------------------
def infer_grid_from_tokens(token_len: int) -> Tuple[Optional[int], Optional[int], bool]:
    side = int(np.sqrt(token_len))
    if side * side == token_len:
        return side, side, False

    side_cls = int(np.sqrt(max(0, token_len - 1)))
    if side_cls * side_cls == token_len - 1:
        return side_cls, side_cls, True

    return None, None, False


def compute_token_centers_from_grid(Hf: int, Wf: int, H_img: int, W_img: int) -> np.ndarray:
    xs = (np.arange(Wf) + 0.5) * (W_img / Wf)
    ys = (np.arange(Hf) + 0.5) * (H_img / Hf)
    xv, yv = np.meshgrid(xs, ys)
    centers = np.stack([xv.reshape(-1), yv.reshape(-1)], axis=1)
    return centers.astype(np.float32)


def scale_bbox_xyxy(bbox_xyxy: List[float], orig_w: int, orig_h: int, proc_w: int, proc_h: int) -> List[float]:
    x1, y1, x2, y2 = bbox_xyxy
    sx = proc_w / max(orig_w, 1)
    sy = proc_h / max(orig_h, 1)
    return [x1 * sx, y1 * sy, x2 * sx, y2 * sy]


def extract_feature_stack(encoded: Any) -> List[torch.Tensor]:
    if isinstance(encoded, torch.Tensor):
        return [encoded]

    if hasattr(encoded, "hidden_states") and encoded.hidden_states is not None:
        hs = [h for h in encoded.hidden_states if isinstance(h, torch.Tensor)]
        if len(hs) > 1 and bool(getattr(encoded, "drop_first_hidden", True)):
            hs = hs[1:]  # drop embedding output; keep encoder block outputs
        if hs:
            return hs

    if isinstance(encoded, (tuple, list)):
        first = encoded[0]
        if isinstance(first, torch.Tensor):
            return [first]
        if isinstance(first, (list, tuple)):
            hs = [x for x in first if isinstance(x, torch.Tensor)]
            if hs:
                return hs
        raise RuntimeError(f"Unsupported tuple/list encode output first={type(first)}")

    if isinstance(encoded, dict):
        hidden = encoded.get("hidden_states", None)
        if isinstance(hidden, (list, tuple)) and len(hidden) > 0:
            hs = [h for h in hidden if isinstance(h, torch.Tensor)]
            if len(hs) > 1 and bool(encoded.get("drop_first_hidden", True)):
                hs = hs[1:]  # drop embedding output; keep encoder block outputs
            if hs:
                return hs

        for key in ("image_features", "last_hidden_state"):
            value = encoded.get(key, None)
            if isinstance(value, torch.Tensor):
                return [value]

        for value in encoded.values():
            if isinstance(value, torch.Tensor):
                return [value]

    raise RuntimeError(f"Unsupported _encode_image output type: {type(encoded)}")


def resolve_layer_indices(layer_spec: str, num_layers: int) -> List[Tuple[str, int]]:
    req = [x.strip() for x in str(layer_spec).split(",") if x.strip()]
    if not req:
        req = ["last"]

    out = []
    for tag in req:
        low = tag.lower()
        if low == "last":
            idx = num_layers - 1
        elif low == "early":
            idx = max(0, num_layers // 4)
        elif low == "mid":
            idx = max(0, num_layers // 2)
        elif low == "late":
            idx = max(0, (num_layers * 3) // 4)
        else:
            idx = int(tag)
            if idx < 0:
                idx = num_layers + idx
            idx = max(0, min(num_layers - 1, idx))
        out.append((tag, idx))
    return out


def encode_image_with_source(
    model,
    pixel_values: torch.Tensor,
    feature_source: str,
    output_hidden_states: bool,
):
    source = str(feature_source).lower()
    if source == "vision_last":
        if output_hidden_states:
            try:
                return model._encode_image(pixel_values, output_hidden_states=True)
            except TypeError:
                return model._encode_image(pixel_values)
        return model._encode_image(pixel_values)

    if source == "vision_stack":
        if not output_hidden_states:
            return model._encode_image(pixel_values)

        vision_tower = getattr(model, "vision_tower", None)
        if vision_tower is None or not hasattr(vision_tower, "blocks"):
            v_last = model._encode_image(pixel_values)
            return {
                "hidden_states": [v_last],
                "source": "vision_last_fallback",
                "drop_first_hidden": False,
            }

        stage_outputs: List[Optional[torch.Tensor]] = [None] * len(vision_tower.blocks)
        handles = []

        def _make_hook(i: int):
            def _hook(_module, _inputs, output):
                x = output
                if isinstance(x, (tuple, list)) and len(x) > 0:
                    x = x[0]
                if isinstance(x, torch.Tensor):
                    stage_outputs[i] = x
            return _hook

        for i, block in enumerate(vision_tower.blocks):
            handles.append(block.register_forward_hook(_make_hook(i)))

        try:
            v_last = model._encode_image(pixel_values)
        finally:
            for h in handles:
                h.remove()

        hs = [x for x in stage_outputs if isinstance(x, torch.Tensor)]
        if not hs:
            hs = [v_last]
        hs = hs + [v_last]
        return {
            "hidden_states": hs,
            "last_hidden_state": v_last,
            "image_features": v_last,
            "source": "vision_stack",
            "drop_first_hidden": False,
        }

    if source == "encoder_hidden":
        image_features = model._encode_image(pixel_values)
        if not output_hidden_states:
            return image_features
        encoder = model.get_encoder()
        attention_mask = torch.ones(
            image_features.shape[:2],
            device=image_features.device,
            dtype=torch.long,
        )
        enc_outputs = encoder(
            input_ids=None,
            attention_mask=attention_mask,
            head_mask=None,
            inputs_embeds=image_features,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )
        return {
            "hidden_states": enc_outputs.hidden_states,
            "last_hidden_state": enc_outputs.last_hidden_state,
            "image_features": image_features,
            "source": "encoder_hidden",
            "drop_first_hidden": True,
        }

    raise ValueError(f"Unsupported feature_source: {feature_source}")


def tensor_to_tokens(feats: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor], int, int, Optional[int], Optional[int]]:
    """
    Return normalized patch tokens and optional cls token:
      patch_tokens: [B,N,D]
      cls_tokens: [B,1,D] or None
      grid_h, grid_w: -1 when unavailable
      num_patch_tokens, dim
    """
    if feats.dim() == 4:
        b, c, h, w = feats.shape
        patch_tokens = feats.permute(0, 2, 3, 1).reshape(b, h * w, c)
        cls_tokens = None
        grid_h, grid_w = int(h), int(w)
    elif feats.dim() == 3:
        b, n, d = feats.shape
        gh, gw, has_cls = infer_grid_from_tokens(n)
        patch_tokens = feats
        cls_tokens = None
        if has_cls:
            cls_tokens = feats[:, :1, :].contiguous()
            patch_tokens = feats[:, 1:, :].contiguous()
        grid_h = int(gh) if gh is not None and gw is not None else -1
        grid_w = int(gw) if gh is not None and gw is not None else -1
    else:
        raise RuntimeError(f"Unsupported feature shape: {tuple(feats.shape)}")

    patch_tokens = torch.nn.functional.normalize(patch_tokens.float(), p=2, dim=-1)
    if cls_tokens is not None:
        cls_tokens = torch.nn.functional.normalize(cls_tokens.float(), p=2, dim=-1)

    n_patch = int(patch_tokens.shape[1])
    dim = int(patch_tokens.shape[2])
    return patch_tokens, cls_tokens, grid_h, grid_w, n_patch, dim


def maybe_topk_obj_indices(obj_idx: Optional[np.ndarray], token_xy: Optional[np.ndarray], bbox_proc_est: List[float], topk_tokens: int):
    if topk_tokens <= 0:
        return obj_idx
    if obj_idx is None or obj_idx.size == 0:
        return obj_idx
    if token_xy is None or obj_idx.size <= topk_tokens:
        return obj_idx

    x1, y1, x2, y2 = bbox_proc_est
    cx0 = 0.5 * (x1 + x2)
    cy0 = 0.5 * (y1 + y2)
    centers = token_xy[obj_idx]
    dist = (centers[:, 0] - cx0) ** 2 + (centers[:, 1] - cy0) ** 2
    keep = np.argsort(dist)[:topk_tokens]
    return obj_idx[keep].astype(np.int32)


@torch.no_grad()
def encode_and_save_batch(
    model,
    batch_imgs: List[torch.Tensor],
    batch_meta: List[dict],
    device: torch.device,
    amp_dtype: torch.dtype,
    layer_spec: str,
    requested_layer_tags: List[str],
    feature_source: str,
    allow_repeated_layer_indices: bool,
    topk_tokens: int,
):
    pixel_values = torch.cat(batch_imgs, dim=0).to(device)

    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
        encoded = encode_image_with_source(
            model=model,
            pixel_values=pixel_values,
            feature_source=feature_source,
            output_hidden_states=True,
        )

    stack = extract_feature_stack(encoded)
    layer_pairs = resolve_layer_indices(layer_spec=layer_spec, num_layers=len(stack))
    if len(requested_layer_tags) > 1:
        uniq = {idx for _, idx in layer_pairs}
        if (len(uniq) < len(requested_layer_tags)) and (not allow_repeated_layer_indices):
            raise RuntimeError(
                "Resolved repeated layer indices for multi-layer bank build. "
                f"layer_spec={layer_spec}, num_layers={len(stack)}, resolved={layer_pairs}. "
                "This would create pseudo multi-layer bank; use --allow_repeated_layer_indices to override."
            )

    proc_h = int(pixel_values.shape[-2])
    proc_w = int(pixel_values.shape[-1])

    for i in range(pixel_values.shape[0]):
        meta = batch_meta[i]
        s = meta["sel"]
        img: Image.Image = meta["img"]
        orig_w, orig_h = img.size

        bbox_xyxy = s["bbox_xyxy"]
        bbox_proc_est = scale_bbox_xyxy(bbox_xyxy, orig_w, orig_h, proc_w, proc_h)

        for layer_tag, layer_idx in layer_pairs:
            feats = stack[layer_idx]
            patch_tokens, cls_tokens, grid_h, grid_w, _, _ = tensor_to_tokens(feats)

            tokens = patch_tokens[i].detach().cpu().numpy().astype(np.float16)
            cls_np = None
            if cls_tokens is not None:
                cls_np = cls_tokens[i].detach().cpu().numpy().astype(np.float16)

            token_xy = None
            if grid_h > 0 and grid_w > 0 and grid_h * grid_w == tokens.shape[0]:
                token_xy = compute_token_centers_from_grid(grid_h, grid_w, proc_h, proc_w)

            obj_idx = None
            if token_xy is not None:
                x1, y1, x2, y2 = bbox_proc_est
                m = (
                    (token_xy[:, 0] >= x1)
                    & (token_xy[:, 0] <= x2)
                    & (token_xy[:, 1] >= y1)
                    & (token_xy[:, 1] <= y2)
                )
                obj_idx = np.where(m)[0].astype(np.int32)
                obj_idx = maybe_topk_obj_indices(
                    obj_idx=obj_idx,
                    token_xy=token_xy,
                    bbox_proc_est=bbox_proc_est,
                    topk_tokens=topk_tokens,
                )

            payload = dict(
                image_id=np.int64(meta["img_id"]),
                feature_source=str(feature_source),
                layer_tag=str(layer_tag),
                layer_index=np.int32(layer_idx),
                num_layers_available=np.int32(len(stack)),
                tokens=tokens,
                cls_token=cls_np,
                token_xy=token_xy,
                grid_hw=np.array([grid_h, grid_w], dtype=np.int32),
                proc_hw=np.array([proc_h, proc_w], dtype=np.int32),
                orig_hw=np.array([orig_h, orig_w], dtype=np.int32),
                bbox_xyxy_orig=np.array(bbox_xyxy, dtype=np.float32),
                bbox_xyxy_proc_est=np.array(bbox_proc_est, dtype=np.float32),
                obj_idx_proc_est=obj_idx,
                area_ratio=np.float32(s["area_ratio"]),
                num_instances=np.int32(s["num_instances"]),
            )

            out_path = meta["out_paths"][str(layer_tag)]
            np.savez_compressed(out_path, **payload)

    return layer_pairs


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", type=str, required=True)
    ap.add_argument("--instances_json", type=str, required=True)

    ap.add_argument("--model_path", type=str, required=True)
    ap.add_argument("--processor_path", type=str, required=True)

    ap.add_argument("--out_root", type=str, required=True)

    ap.add_argument("--k_per_class", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--feature_source",
        type=str,
        default="auto",
        choices=["auto", "vision_last", "vision_stack", "encoder_hidden"],
        help="auto: use vision_stack when requesting multi-layer, else vision_last.",
    )
    ap.add_argument(
        "--allow_repeated_layer_indices",
        action="store_true",
        help="Allow repeated resolved layer indices (unsafe; may produce pseudo multi-layer bank).",
    )

    ap.add_argument("--layer_spec", type=str, default="last", help="e.g. last or early,mid,late")
    ap.add_argument(
        "--flat_last_compat",
        action="store_true",
        help="Also write last-layer copies to legacy flat path bank_root/<class>/<image>.npz",
    )

    ap.add_argument("--prefer_single_instance", action="store_true")
    ap.add_argument("--dominance_ratio", type=float, default=1.5)
    ap.add_argument(
        "--topk_tokens",
        type=int,
        default=0,
        help="0 = keep all selected object tokens in obj_idx; >0 keeps nearest topK object indices in obj_idx.",
    )
    ap.add_argument("--min_area_ratio_schedule", type=str, default="0.25,0.20,0.15,0.10,0.07,0.05,0.03")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoProcessor

    requested_layer_tags = [x.strip() for x in str(args.layer_spec).split(",") if x.strip()]
    if not requested_layer_tags:
        requested_layer_tags = ["last"]
    if args.feature_source == "auto":
        feature_source = "vision_stack" if len(requested_layer_tags) > 1 else "vision_last"
    else:
        feature_source = args.feature_source

    out_root = Path(args.out_root)
    bank_root = out_root / "banks" / "florence2-large" / "image_features"
    bank_root.mkdir(parents=True, exist_ok=True)

    meta_root = bank_root / "_meta"
    meta_root.mkdir(parents=True, exist_ok=True)

    min_area_ratio_schedule = tuple(float(x) for x in args.min_area_ratio_schedule.split(","))

    images, categories, img_to_anns = load_coco_instances(args.instances_json)
    cat_ids = sorted(categories.keys())
    print(f"[COCO] images={len(images)} categories={len(cat_ids)} annotations(images with anns)={len(img_to_anns)}")

    processor = AutoProcessor.from_pretrained(args.processor_path, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=True)
    model.eval()

    device = torch.device(args.device)
    model.to(device)

    if args.dtype == "fp16":
        amp_dtype = torch.float16
    elif args.dtype == "bf16":
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float32

    manifest = {
        "model_path": args.model_path,
        "processor_path": args.processor_path,
        "images_dir": args.images_dir,
        "instances_json": args.instances_json,
        "k_per_class": args.k_per_class,
        "dtype": args.dtype,
        "feature_source": feature_source,
        "layer_spec_requested": args.layer_spec,
        "layer_tags_requested": requested_layer_tags,
        "bank_structure": "layered",
        "flat_last_compat": bool(args.flat_last_compat),
        "allow_repeated_layer_indices": bool(args.allow_repeated_layer_indices),
        "categories": [],
        "resolved_layers": None,
        "note": "Per-layer Florence image feature bank: bank_root/<layer_tag>/<class>/<image_id>.npz",
    }

    for cat_id in cat_ids:
        cat_name = categories[cat_id]
        safe_name = cat_name.replace(" ", "_").replace("/", "_")

        class_dirs: Dict[str, Path] = {}
        for tag in requested_layer_tags:
            class_dir = bank_root / tag / safe_name
            class_dir.mkdir(parents=True, exist_ok=True)
            class_dirs[tag] = class_dir

        if args.flat_last_compat:
            flat_dir = bank_root / safe_name
            flat_dir.mkdir(parents=True, exist_ok=True)
        else:
            flat_dir = None

        selected = select_images_for_category(
            cat_id=cat_id,
            images=images,
            img_to_anns=img_to_anns,
            k=args.k_per_class,
            prefer_single_instance=args.prefer_single_instance,
            min_area_ratio_schedule=min_area_ratio_schedule,
            dominance_ratio=args.dominance_ratio,
        )

        sel_meta_dir = meta_root / safe_name
        sel_meta_dir.mkdir(parents=True, exist_ok=True)
        sel_path = sel_meta_dir / "selected.jsonl"
        with sel_path.open("w", encoding="utf-8") as f:
            for s in selected:
                s2 = dict(s)
                s2["category_id"] = int(cat_id)
                s2["category_name"] = cat_name
                f.write(json.dumps(s2, ensure_ascii=False) + "\n")

        batch_imgs = []
        batch_meta = []

        pbar = tqdm(selected, desc=f"[{cat_id:02d}] {cat_name} (selected={len(selected)})", ncols=120)
        for s in pbar:
            img_id = int(s["image_id"])
            npz_name = f"{img_id:012d}.npz"

            out_paths = {tag: class_dirs[tag] / npz_name for tag in requested_layer_tags}
            if args.resume:
                all_exist = all(path.exists() for path in out_paths.values())
                flat_exist = (flat_dir is None) or ((flat_dir / npz_name).exists())
                if all_exist and flat_exist:
                    continue

            img_path = Path(args.images_dir) / s["file_name"]
            if not img_path.exists():
                pbar.set_postfix({"missing": str(img_path)})
                continue

            img = Image.open(img_path).convert("RGB")
            pixel_values = processor.image_processor(images=img, do_normalize=True, return_tensors="pt")["pixel_values"]

            batch_imgs.append(pixel_values)
            batch_meta.append(
                {
                    "img": img,
                    "img_id": img_id,
                    "img_path": str(img_path),
                    "sel": s,
                    "out_paths": {k: str(v) for k, v in out_paths.items()},
                    "flat_last_path": str(flat_dir / npz_name) if flat_dir is not None else None,
                }
            )

            if len(batch_imgs) >= args.batch_size:
                layer_pairs = encode_and_save_batch(
                    model=model,
                    batch_imgs=batch_imgs,
                    batch_meta=batch_meta,
                    device=device,
                    amp_dtype=amp_dtype,
                    layer_spec=args.layer_spec,
                    requested_layer_tags=requested_layer_tags,
                    feature_source=feature_source,
                    allow_repeated_layer_indices=args.allow_repeated_layer_indices,
                    topk_tokens=args.topk_tokens,
                )
                if manifest["resolved_layers"] is None:
                    manifest["resolved_layers"] = [{"layer_tag": t, "layer_index": int(i)} for t, i in layer_pairs]

                if args.flat_last_compat:
                    for bm in batch_meta:
                        out_paths = bm["out_paths"]
                        src = out_paths.get("last", None)
                        dst = bm.get("flat_last_path", None)
                        if src and dst:
                            src_p = Path(src)
                            dst_p = Path(dst)
                            if src_p.exists() and (not dst_p.exists() or not args.resume):
                                dst_p.write_bytes(src_p.read_bytes())

                batch_imgs, batch_meta = [], []

        if len(batch_imgs) > 0:
            layer_pairs = encode_and_save_batch(
                model=model,
                batch_imgs=batch_imgs,
                batch_meta=batch_meta,
                device=device,
                amp_dtype=amp_dtype,
                layer_spec=args.layer_spec,
                requested_layer_tags=requested_layer_tags,
                feature_source=feature_source,
                allow_repeated_layer_indices=args.allow_repeated_layer_indices,
                topk_tokens=args.topk_tokens,
            )
            if manifest["resolved_layers"] is None:
                manifest["resolved_layers"] = [{"layer_tag": t, "layer_index": int(i)} for t, i in layer_pairs]

            if args.flat_last_compat:
                for bm in batch_meta:
                    out_paths = bm["out_paths"]
                    src = out_paths.get("last", None)
                    dst = bm.get("flat_last_path", None)
                    if src and dst:
                        src_p = Path(src)
                        dst_p = Path(dst)
                        if src_p.exists() and (not dst_p.exists() or not args.resume):
                            dst_p.write_bytes(src_p.read_bytes())

        manifest["categories"].append(
            {
                "category_id": int(cat_id),
                "category_name": cat_name,
                "selected_count": len(selected),
                "layer_dirs": {tag: str(path) for tag, path in class_dirs.items()},
                "selection_meta": str(sel_path),
            }
        )

    (bank_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Wrote manifest: {bank_root / 'manifest.json'}")
    print(f"[DONE] Bank root: {bank_root}")


if __name__ == "__main__":
    main()
