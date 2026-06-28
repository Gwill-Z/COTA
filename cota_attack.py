import argparse
import hashlib
import importlib
import json
import os
import random
import traceback
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataset import CrossVLAD_Dataset
from utils.attack_tool import load_model


def safe_cat_name(name: str) -> str:
    return str(name).replace(" ", "_").replace("/", "_")


def safe_tag(name: str) -> str:
    s = str(name).strip()
    for ch in ["/", " ", ",", ":", ";", "|", "=", "+", "(", ")", "[", "]", "{", "}"]:
        s = s.replace(ch, "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


def fmt_float_tag(x: float) -> str:
    s = f"{float(x):.4f}".rstrip("0").rstrip(".")
    return s.replace("-", "m").replace(".", "p")


def indices_sha1(indices: np.ndarray) -> str:
    arr = np.asarray(indices, dtype=np.int64).reshape(-1)
    return hashlib.sha1(arr.tobytes()).hexdigest()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def unwrap_singleton(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().tolist()
    while isinstance(x, (list, tuple)) and len(x) == 1:
        x = x[0]
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().tolist()
    return x


def to_bbox_xywh(label_box) -> List[float]:
    box = unwrap_singleton(label_box)
    if isinstance(box, (list, tuple)) and len(box) > 0 and isinstance(box[0], (list, tuple)):
        box = unwrap_singleton(box[0])
    out = []
    for v in box:
        if isinstance(v, torch.Tensor):
            out.append(float(v.item()))
        else:
            out.append(float(v))
    box = out
    if len(box) != 4:
        raise ValueError(f"Invalid bbox format: {box}")
    return box


def tensor01_to_pil(x01: torch.Tensor) -> Image.Image:
    x = (x01.detach().clamp(0, 1) * 255.0).round().to(torch.uint8)
    x = x.permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(x)


def build_pixel_bbox_mask(bbox_xyxy, proc_h: int, proc_w: int, device=None):
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    x1i = int(max(0, np.floor(x1)))
    y1i = int(max(0, np.floor(y1)))
    x2i = int(min(proc_w - 1, np.ceil(x2)))
    y2i = int(min(proc_h - 1, np.ceil(y2)))
    m = torch.zeros((1, 1, proc_h, proc_w), device=device, dtype=torch.float32)
    m[:, :, y1i:y2i + 1, x1i:x2i + 1] = 1.0
    return m


def bbox_indices_from_coords(coords: torch.Tensor, bbox_xyxy) -> torch.Tensor:
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    cx = coords[:, 0]
    cy = coords[:, 1]
    m = (cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)
    return torch.nonzero(m, as_tuple=False).squeeze(1).long()


def pairwise_cost_cosine(src: torch.Tensor, tgt: torch.Tensor):
    sim = src @ tgt.t()
    return 2.0 - 2.0 * sim


def pairwise_cost_coord(src_rel: torch.Tensor, tgt_rel: torch.Tensor):
    # squared L2 in relative bbox coordinates
    d = src_rel[:, None, :] - tgt_rel[None, :, :]
    return (d * d).sum(dim=-1)


def normalize_rel_coords(coords: torch.Tensor, bbox_xyxy) -> torch.Tensor:
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    w = max(1e-6, x2 - x1)
    h = max(1e-6, y2 - y1)
    out = coords.clone()
    out[:, 0] = (out[:, 0] - x1) / w
    out[:, 1] = (out[:, 1] - y1) / h
    return out


def uot_sinkhorn_loss(C, a, b, eps=0.05, tau=1.0, iters=30, return_plan=False):
    C = C.clamp(min=0)
    tiny = 1e-8
    K = torch.exp(-C / eps).clamp(min=tiny)
    lam = tau / (tau + eps)

    u = torch.ones((C.shape[0],), device=C.device, dtype=C.dtype)
    v = torch.ones((C.shape[1],), device=C.device, dtype=C.dtype)
    for _ in range(iters):
        u = (a / (K @ v + tiny)).pow(lam)
        v = (b / (K.t() @ u + tiny)).pow(lam)

    Pi = u[:, None] * K * v[None, :]
    transport = (Pi * C).sum()
    entropy = (Pi * (torch.log(Pi + tiny) - 1.0)).sum()
    marg_a = Pi.sum(dim=1) + tiny
    marg_b = Pi.sum(dim=0) + tiny
    kl_a = (marg_a * (torch.log(marg_a) - torch.log(a + tiny))).sum()
    kl_b = (marg_b * (torch.log(marg_b) - torch.log(b + tiny))).sum()
    loss = transport + eps * entropy + tau * (kl_a + kl_b)
    if return_plan:
        return loss, Pi
    return loss


def transport_contrastive_loss(src, tgt, src_orig, Pi, alpha_push=0.5):
    """Transport-weighted contrastive loss (V2 core innovation).

    Args:
        src:      [n, D] current adversarial source object tokens (L2-normalized)
        tgt:      [m, D] target prototype tokens (L2-normalized)
        src_orig: [n, D] clean image source object tokens (L2-normalized, detached)
        Pi:       [n, m] UOT transport plan matrix
        alpha_push: weight for the push-away term

    Returns:
        scalar loss
    """
    # Pull: OT-paired (src_i, tgt_j) should be similar
    sim_to_tgt = src @ tgt.T  # [n, m]
    pull = -(Pi * sim_to_tgt).sum()

    # Push: heavily-transported tokens should move away from original identity
    transport_mass = Pi.sum(dim=1)  # [n]
    sim_to_orig = (src * src_orig).sum(dim=-1)  # [n]
    push = alpha_push * (transport_mass * sim_to_orig).sum()

    return pull + push


class PrototypeBank:
    def __init__(self, bank_root: str, cache_classes: int = 2, allow_layer_mismatch: bool = False):
        self.bank_root = Path(bank_root)
        self.cache_classes = cache_classes
        self.allow_layer_mismatch = allow_layer_mismatch
        self.layered = False

        self.class_to_files: Dict[str, List[Path]] = {}
        self.layer_to_class_to_files: Dict[str, Dict[str, List[Path]]] = {}
        self.layer_to_class_to_stem: Dict[str, Dict[str, Dict[str, Path]]] = {}

        self.cache = OrderedDict()  # class -> list[loaded npz dict] for flat bank
        self.npz_cache = OrderedDict()  # path -> loaded npz dict
        self.layer_intersection_cache: Dict[Tuple[str, Tuple[str, ...]], List[str]] = {}
        self._build_index()

    def _is_layer_dir(self, d: Path) -> bool:
        if not d.is_dir():
            return False
        for sub in d.iterdir():
            if sub.is_dir() and any(sub.glob("*.npz")):
                return True
        return False

    @staticmethod
    def _load_optional_npz(data, key: str):
        if key not in data.files:
            return None
        arr = data[key]
        if arr is None:
            return None
        if isinstance(arr, np.ndarray) and arr.dtype == object:
            if arr.shape == ():
                v = arr.item()
                if v is None:
                    return None
                return v
            if arr.size == 1 and arr.reshape(-1)[0] is None:
                return None
        return arr

    def _load_npz_item(self, p: Path):
        key = str(p)
        if key in self.npz_cache:
            self.npz_cache.move_to_end(key)
            return self.npz_cache[key]
        data = np.load(p, allow_pickle=True)
        item = {
            "path": key,
            "tokens": data["tokens"],
            "token_xy": self._load_optional_npz(data, "token_xy"),
            "bbox_proc_est": self._load_optional_npz(data, "bbox_xyxy_proc_est"),
            "obj_idx": self._load_optional_npz(data, "obj_idx_proc_est"),
            "layer_tag": str(self._load_optional_npz(data, "layer_tag")) if "layer_tag" in data.files else None,
            "image_id": int(self._load_optional_npz(data, "image_id")) if "image_id" in data.files else None,
        }
        self.npz_cache[key] = item
        # cheap cap to avoid unbounded memory when sampling many classes/layers
        while len(self.npz_cache) > 4096:
            self.npz_cache.popitem(last=False)
        return item

    def _select_tokens(self, item, max_obj_tokens: int):
        tokens = item["tokens"]
        token_xy = item["token_xy"]
        bbox = item["bbox_proc_est"]
        obj_idx = item["obj_idx"]

        n_tokens = tokens.shape[0]
        n_xy = token_xy.shape[0] if token_xy is not None else n_tokens
        # Ratio for mapping between token space and coord space
        # (e.g. pre-merge tokens=1200 vs post-merge token_xy=300 → ratio=4)
        xy_to_tok_ratio = n_tokens / max(n_xy, 1)

        sel = None
        if token_xy is not None and bbox is not None:
            bbox_arr = np.asarray(bbox, dtype=np.float32).reshape(-1)
            x1, y1, x2, y2 = bbox_arr.tolist()
            cx = token_xy[:, 0]
            cy = token_xy[:, 1]
            sel_xy = np.where((cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2))[0].astype(np.int32)
            if xy_to_tok_ratio > 1.5 and sel_xy.size > 0:
                # Map coord-space indices to token-space indices
                r = int(round(xy_to_tok_ratio))
                sel = np.concatenate([np.arange(i * r, min((i + 1) * r, n_tokens)) for i in sel_xy]).astype(np.int32)
                sel = sel[sel < n_tokens]  # safety clip for post-merge scenarios
            elif xy_to_tok_ratio < (1.0 / 1.5) and sel_xy.size > 0:
                # tokens are post-merge (fewer), coords are pre-merge (more):
                # map pre-merge coord indices → post-merge token indices by dividing
                r = int(round(1.0 / xy_to_tok_ratio))
                sel = np.unique(sel_xy // r).astype(np.int32)
                sel = sel[sel < n_tokens]
            elif sel_xy.size > 0:
                sel = sel_xy
        elif obj_idx is not None:
            sel = np.asarray(obj_idx, dtype=np.int32).reshape(-1)

        if sel is None or sel.size < 4:
            sel = np.arange(n_tokens, dtype=np.int32)

        if sel.size > max_obj_tokens and token_xy is not None and bbox is not None:
            bbox_arr = np.asarray(bbox, dtype=np.float32).reshape(-1)
            x1, y1, x2, y2 = bbox_arr.tolist()
            cx0 = (x1 + x2) / 2.0
            cy0 = (y1 + y2) / 2.0
            # Map sel (token-space) indices to coord space for distance calc
            if xy_to_tok_ratio > 1.5:
                r = int(round(xy_to_tok_ratio))
                sel_xy_idx = np.clip(sel // r, 0, n_xy - 1)
                centers = token_xy[sel_xy_idx]
            elif xy_to_tok_ratio < (1.0 / 1.5):
                # post-merge tokens, pre-merge coords: multiply to map back
                r = int(round(1.0 / xy_to_tok_ratio))
                sel_xy_idx = np.clip(sel * r, 0, n_xy - 1)
                centers = token_xy[sel_xy_idx]
            else:
                safe_sel = np.clip(sel, 0, n_xy - 1)
                centers = token_xy[safe_sel]
            dist = (centers[:, 0] - cx0) ** 2 + (centers[:, 1] - cy0) ** 2
            sel = sel[np.argsort(dist)[:max_obj_tokens]]
        elif sel.size > max_obj_tokens:
            sel = np.random.choice(sel, size=max_obj_tokens, replace=False)

        return sel

    def _to_tensors(self, item, sel, device: torch.device):
        tokens = item["tokens"]
        token_xy = item["token_xy"]
        bbox = item["bbox_proc_est"]

        toks = torch.from_numpy(tokens[sel].astype(np.float32)).to(device)
        toks = F.normalize(toks, p=2, dim=-1)
        coords_t = None
        if token_xy is not None:
            n_xy = token_xy.shape[0]
            n_tokens = tokens.shape[0]
            if n_tokens != n_xy and n_xy > 0 and n_tokens > 0:
                if n_tokens > n_xy:
                    # More tokens than coords (pre-merge tokens, post-merge coords):
                    # divide token index to get coord index
                    r = int(round(n_tokens / n_xy))
                    sel_xy = np.clip(sel // r, 0, n_xy - 1)
                else:
                    # Fewer tokens than coords (post-merge tokens, pre-merge coords):
                    # multiply token index to get coord index
                    r = int(round(n_xy / n_tokens))
                    sel_xy = np.clip(sel * r, 0, n_xy - 1)
                coords_t = torch.from_numpy(token_xy[sel_xy].astype(np.float32)).to(device)
            else:
                safe_sel = np.clip(sel, 0, max(n_xy - 1, 0))
                coords_t = torch.from_numpy(token_xy[safe_sel].astype(np.float32)).to(device)

        bbox_out = None
        if bbox is not None:
            bbox_arr = np.asarray(bbox, dtype=np.float32).reshape(-1).tolist()
            bbox_out = [float(x) for x in bbox_arr]

        meta = {
            "proto_path": item["path"],
            "num_tokens_all": int(tokens.shape[0]),
            "num_tokens_sel": int(sel.size),
            "has_coords": bool(coords_t is not None),
            "bbox_proc_est": bbox_out,
            "image_id": item.get("image_id", None),
            "layer_tag": item.get("layer_tag", None),
        }
        return toks, coords_t, meta

    def _build_index(self):
        if not self.bank_root.exists():
            raise FileNotFoundError(f"Bank root not found: {self.bank_root}")

        child_dirs = sorted([d for d in self.bank_root.iterdir() if d.is_dir()])
        layer_dirs = [d for d in child_dirs if self._is_layer_dir(d)]
        flat_class_dirs = [d for d in child_dirs if any(d.glob("*.npz"))]

        if layer_dirs:
            self.layered = True
            for layer_dir in layer_dirs:
                layer_name = layer_dir.name
                class_map = {}
                stem_map = {}
                for cls_dir in sorted([d for d in layer_dir.iterdir() if d.is_dir()]):
                    files = sorted([p for p in cls_dir.glob("*.npz") if p.is_file()])
                    if not files:
                        continue
                    class_map[cls_dir.name] = files
                    stem_map[cls_dir.name] = {p.stem: p for p in files}
                if class_map:
                    self.layer_to_class_to_files[layer_name] = class_map
                    self.layer_to_class_to_stem[layer_name] = stem_map
            if not self.layer_to_class_to_files:
                raise FileNotFoundError(f"No layered prototypes found under {self.bank_root}")
            return

        for d in flat_class_dirs:
            files = sorted([p for p in d.glob("*.npz") if p.is_file()])
            if files:
                self.class_to_files[d.name] = files
        if not self.class_to_files:
            raise FileNotFoundError(f"No prototypes found under {self.bank_root}")

    def available_layers(self) -> List[str]:
        return sorted(self.layer_to_class_to_files.keys()) if self.layered else []

    def _resolve_layer_name(self, requested_name: str, cat_safe_name: str) -> Optional[str]:
        if not self.layered:
            return None
        if requested_name in self.layer_to_class_to_files:
            if cat_safe_name in self.layer_to_class_to_files[requested_name]:
                return requested_name

        if len(self.layer_to_class_to_files) == 1:
            only = next(iter(self.layer_to_class_to_files.keys()))
            if cat_safe_name in self.layer_to_class_to_files[only]:
                return only

        # case-insensitive lookup
        low = str(requested_name).lower()
        for layer_name in self.layer_to_class_to_files.keys():
            if layer_name.lower() == low and cat_safe_name in self.layer_to_class_to_files[layer_name]:
                return layer_name

        return None

    def has_class(self, cat_safe_name: str, layer_name: Optional[str] = None) -> bool:
        if not self.layered:
            return cat_safe_name in self.class_to_files and len(self.class_to_files[cat_safe_name]) > 0

        if layer_name is None:
            for class_map in self.layer_to_class_to_files.values():
                if cat_safe_name in class_map and len(class_map[cat_safe_name]) > 0:
                    return True
            return False
        resolved = self._resolve_layer_name(layer_name, cat_safe_name)
        if resolved is None:
            return False
        return cat_safe_name in self.layer_to_class_to_files[resolved] and len(self.layer_to_class_to_files[resolved][cat_safe_name]) > 0

    def _load_class(self, cat_safe_name: str):
        if cat_safe_name in self.cache:
            self.cache.move_to_end(cat_safe_name)
            return
        if self.layered:
            raise RuntimeError("_load_class is only used for flat bank.")
        if not self.has_class(cat_safe_name=cat_safe_name):
            raise FileNotFoundError(f"No prototypes for class '{cat_safe_name}' under {self.bank_root}")

        while len(self.cache) >= self.cache_classes:
            self.cache.popitem(last=False)

        items = []
        for p in self.class_to_files[cat_safe_name]:
            items.append(self._load_npz_item(p))
        self.cache[cat_safe_name] = items

    def _sample_from_flat(
        self,
        cat_safe_name: str,
        device: torch.device,
        max_obj_tokens: int = 128,
        mode: str = "fixed",
        fixed_idx: Optional[int] = None,
    ):
        self._load_class(cat_safe_name)
        items = self.cache[cat_safe_name]
        if mode == "fixed" and fixed_idx is not None:
            k = int(fixed_idx) % len(items)
        else:
            k = random.randrange(len(items))
        item = items[k]
        sel = self._select_tokens(item=item, max_obj_tokens=max_obj_tokens)
        toks, coords_t, meta = self._to_tensors(item=item, sel=sel, device=device)
        meta["sample_idx"] = int(k)
        return toks, coords_t, meta

    def _candidate_stems(self, cat_safe_name: str, layer_names: List[str]) -> List[str]:
        key = (cat_safe_name, tuple(layer_names))
        if key in self.layer_intersection_cache:
            return self.layer_intersection_cache[key]
        stems: Optional[set] = None
        for lname in layer_names:
            if cat_safe_name not in self.layer_to_class_to_stem[lname]:
                stems = set()
                break
            cur = set(self.layer_to_class_to_stem[lname][cat_safe_name].keys())
            stems = cur if stems is None else (stems & cur)
        out = sorted(list(stems or []))
        self.layer_intersection_cache[key] = out
        return out

    def sample_tokens_for_layers(
        self,
        cat_safe_name: str,
        layer_names: List[str],
        device: torch.device,
        max_obj_tokens: int = 128,
        mode: str = "fixed",
        fixed_idx: Optional[int] = None,
    ):
        if not layer_names:
            raise ValueError("layer_names is empty.")

        if not self.layered:
            if len(layer_names) > 1 and not self.allow_layer_mismatch:
                raise RuntimeError(
                    f"Requested multi-layer target tokens {layer_names}, but bank is single-layer at {self.bank_root}. "
                    "Use a per-layer bank or pass --allow_layer_mismatch for transitional ablations."
                )
            toks, coords_t, meta = self._sample_from_flat(
                cat_safe_name=cat_safe_name,
                device=device,
                max_obj_tokens=max_obj_tokens,
                mode="fixed" if mode == "fixed" else "random",
                fixed_idx=fixed_idx,
            )
            out = {}
            for lname in layer_names:
                layer_meta = dict(meta)
                layer_meta.update(
                    {
                        "requested_layer": lname,
                        "resolved_layer": "flat",
                    }
                )
                out[lname] = (toks, coords_t, layer_meta)
            return out, {"sample_stem": None, "resolved_layers": {lname: "flat" for lname in layer_names}}

        resolved = []
        for lname in layer_names:
            r = self._resolve_layer_name(requested_name=lname, cat_safe_name=cat_safe_name)
            if r is None:
                if self.allow_layer_mismatch:
                    # fallback: first layer that has this class
                    found = None
                    for layer_avail, class_map in self.layer_to_class_to_files.items():
                        if cat_safe_name in class_map and len(class_map[cat_safe_name]) > 0:
                            found = layer_avail
                            break
                    if found is None:
                        raise FileNotFoundError(
                            f"Class '{cat_safe_name}' not found in any layer under {self.bank_root}"
                        )
                    r = found
                else:
                    raise FileNotFoundError(
                        f"Layer '{lname}' for class '{cat_safe_name}' not found under {self.bank_root}. "
                        f"Available layers: {self.available_layers()}"
                    )
            resolved.append(r)

        stems = self._candidate_stems(cat_safe_name=cat_safe_name, layer_names=resolved)
        if not stems:
            if self.allow_layer_mismatch:
                stems = sorted(list(self.layer_to_class_to_stem[resolved[0]][cat_safe_name].keys()))
            else:
                raise RuntimeError(
                    f"No shared image_ids across layers={resolved} for class='{cat_safe_name}' under {self.bank_root}."
                )

        if mode == "fixed" and fixed_idx is not None:
            k = int(fixed_idx) % len(stems)
        else:
            k = random.randrange(len(stems))
        sample_stem = stems[k]

        out = {}
        resolved_map = {}
        for req_name, layer_name in zip(layer_names, resolved):
            path = self.layer_to_class_to_stem[layer_name][cat_safe_name].get(sample_stem, None)
            if path is None:
                if not self.allow_layer_mismatch:
                    raise RuntimeError(
                        f"Missing sample stem='{sample_stem}' for class='{cat_safe_name}' in layer='{layer_name}'."
                    )
                files = self.layer_to_class_to_files[layer_name][cat_safe_name]
                path = files[k % len(files)]

            item = self._load_npz_item(path)
            sel = self._select_tokens(item=item, max_obj_tokens=max_obj_tokens)
            toks, coords_t, meta = self._to_tensors(item=item, sel=sel, device=device)
            meta.update(
                {
                    "sample_stem": sample_stem,
                    "requested_layer": req_name,
                    "resolved_layer": layer_name,
                    "sample_idx": int(k),
                }
            )
            out[req_name] = (toks, coords_t, meta)
            resolved_map[req_name] = layer_name

        return out, {"sample_stem": sample_stem, "resolved_layers": resolved_map}


class Trainer:
    def __init__(
        self,
        model,
        dataset,
        gpu_id: int,
        bank_root: str,
        alpha: float,
        epsilon: float,
        iters: int,
        sinkhorn_iters: int,
        eps_ot: float,
        tau: float,
        max_obj_tokens: int,
        layer_spec: str,
        layer_weights: str,
        ot_mode: str,
        coord_weight: float,
        enable_contrastive_margin: bool,
        contrastive_weight: float,
        contrastive_margin: float,
        enable_transport_contrastive: bool,
        tc_weight: float,
        tc_alpha_push: float,
        allow_layer_mismatch: bool,
        proto_mode: str = "fixed",
        mask_pixels: bool = True,
        seed: int = 42,
        model_name: str = "florence2",
        cache_classes: int = 2,
    ):
        self.model = model
        self.dataset = dataset
        self.gpu_id = gpu_id
        self.device = torch.device(f"cuda:{gpu_id}")
        self.torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.alpha = alpha
        self.epsilon = epsilon
        self.iters = iters
        self.sinkhorn_iters = sinkhorn_iters
        self.eps_ot = eps_ot
        self.tau = tau
        self.max_obj_tokens = max_obj_tokens
        self.layer_spec = layer_spec
        self.layer_weights_raw = layer_weights
        self.ot_mode = ot_mode
        self.coord_weight = coord_weight
        self.enable_contrastive_margin = bool(enable_contrastive_margin)
        self.contrastive_weight = float(contrastive_weight)
        self.contrastive_margin = float(contrastive_margin)
        self.enable_transport_contrastive = bool(enable_transport_contrastive)
        self.tc_weight = float(tc_weight)
        self.tc_alpha_push = float(tc_alpha_push)
        self.allow_layer_mismatch = allow_layer_mismatch
        self.proto_mode = proto_mode
        self.mask_pixels = mask_pixels
        self.model_name = model_name
        self.seed = seed

        self.bank = PrototypeBank(
            bank_root=bank_root,
            cache_classes=cache_classes,
            allow_layer_mismatch=allow_layer_mismatch,
        )
        self.mean, self.std = self._infer_mean_std()

    def _infer_mean_std(self):
        mean = None
        std = None
        # Try model.processor.image_processor (HF standard)
        proc = getattr(self.model, "processor", None)
        if proc is not None:
            ip = getattr(proc, "image_processor", None)
            if ip is not None:
                if hasattr(ip, "image_mean"):
                    mean = torch.tensor(ip.image_mean, dtype=torch.float32).view(1, 3, 1, 1)
                if hasattr(ip, "image_std"):
                    std = torch.tensor(ip.image_std, dtype=torch.float32).view(1, 3, 1, 1)
        # Try model.image_processor directly (Qwen VL adapters use this)
        if mean is None or std is None:
            ip = getattr(self.model, "image_processor", None)
            if ip is not None:
                if hasattr(ip, "image_mean") and mean is None:
                    mean = torch.tensor(ip.image_mean, dtype=torch.float32).view(1, 3, 1, 1)
                if hasattr(ip, "image_std") and std is None:
                    std = torch.tensor(ip.image_std, dtype=torch.float32).view(1, 3, 1, 1)
        # Try model.image_mean / model.image_std (InternVL adapter)
        if mean is None or std is None:
            im = getattr(self.model, "image_mean", None)
            ims = getattr(self.model, "image_std", None)
            if im is not None and mean is None:
                mean = torch.tensor(im, dtype=torch.float32).view(1, 3, 1, 1)
            if ims is not None and std is None:
                std = torch.tensor(ims, dtype=torch.float32).view(1, 3, 1, 1)
        if mean is None or std is None:
            mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        return mean.to(self.device), std.to(self.device)

    def _stable_fixed_idx(self, image_id: int, target_safe: str):
        h = hashlib.sha1(target_safe.encode("utf-8")).hexdigest()
        return (int(image_id) + int(h[:8], 16) + int(self.seed)) % 10_000_000

    def _layer_weights(self, n_layers: int):
        if n_layers <= 0:
            return []
        if not self.layer_weights_raw:
            return [1.0 / n_layers] * n_layers
        vals = [float(x.strip()) for x in self.layer_weights_raw.split(",") if x.strip()]
        if len(vals) != n_layers:
            raise ValueError(f"layer_weights expects {n_layers} values, got {len(vals)}")
        s = sum(vals)
        if s <= 0:
            raise ValueError("layer_weights sum must be > 0")
        return [v / s for v in vals]

    def setup_data(self, all_indices, start_idx, end_idx):
        self.indices = all_indices[start_idx:end_idx]
        self.dataset = Subset(self.dataset, self.indices)
        self.dataloader = DataLoader(self.dataset, batch_size=1, shuffle=False)

    def _build_text_anchor(self, text: str) -> torch.Tensor:
        if not hasattr(self.model, "get_text_embeds"):
            raise RuntimeError("enable_contrastive_margin=True requires model.get_text_embeds().")
        embeds = self.model.get_text_embeds(text)
        if not isinstance(embeds, torch.Tensor) or embeds.dim() != 3:
            raise RuntimeError(f"Unexpected text embedding shape for '{text}': {type(embeds)} / {getattr(embeds, 'shape', None)}")
        vec = embeds.mean(dim=1).float()
        vec = F.normalize(vec, p=2, dim=-1)
        return vec.squeeze(0)

    def _select_src_tokens(self, view, pixel_box):
        tokens = view.tokens
        if tokens.dim() != 3 or tokens.shape[0] != 1:
            raise RuntimeError(f"Invalid token shape from {view.layer_name}: {tuple(tokens.shape)}")

        coords = view.coords
        if coords is not None:
            idx = bbox_indices_from_coords(coords, pixel_box)
            # keep source selection local to object even when bbox selects very few tokens
            if idx.numel() < 4:
                x1, y1, x2, y2 = [float(v) for v in pixel_box]
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                dist = (coords[:, 0] - cx) ** 2 + (coords[:, 1] - cy) ** 2
                k = min(16, int(tokens.shape[1]))
                idx = torch.argsort(dist)[:k].long()
        else:
            idx = torch.arange(tokens.shape[1], device=tokens.device)

        if idx.numel() < 4:
            idx = torch.arange(tokens.shape[1], device=tokens.device)

        # cap source tokens for stable OT compute in high-resolution early vision layers
        if idx.numel() > self.max_obj_tokens:
            if coords is not None:
                x1, y1, x2, y2 = [float(v) for v in pixel_box]
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                csel = coords[idx]
                dist = (csel[:, 0] - cx) ** 2 + (csel[:, 1] - cy) ** 2
                keep = torch.argsort(dist)[: self.max_obj_tokens]
                idx = idx[keep].long()
            else:
                idx = idx[: self.max_obj_tokens].long()

        src_tokens = F.normalize(tokens[0, idx, :], p=2, dim=-1)
        src_coords = coords[idx] if coords is not None else None
        return src_tokens, src_coords, idx

    def attack_one(self, img: Image.Image, img_id, label, save_path: Path):
        try:
            image_id = int(unwrap_singleton(img_id))
            bbox_xywh = to_bbox_xywh(label["source_object_boxes"])
            source_name = str(unwrap_singleton(label["source_object_category"]))
            target_name = str(unwrap_singleton(label["target_object_category"]))
            target_safe = safe_cat_name(target_name)

            if not self.bank.has_class(target_safe):
                raise FileNotFoundError(f"Target class '{target_name}' -> '{target_safe}' not found in bank {self.bank.bank_root}")

            pixel_values, pixel_box = self.model.get_pixel_values(img, bbox_xywh)
            if pixel_box is None:
                raise RuntimeError("Model did not return processed bbox.")
            pixel_values = pixel_values.to(self.device)
            proc_h = int(pixel_values.shape[-2])
            proc_w = int(pixel_values.shape[-1])

            x_pix = (pixel_values * self.std + self.mean).clamp(0, 1)
            if self.mask_pixels:
                mask = build_pixel_bbox_mask(pixel_box, proc_h, proc_w, device=self.device).repeat(1, 3, 1, 1)
            else:
                mask = torch.ones_like(x_pix)

            delta = torch.empty_like(x_pix).uniform_(-self.epsilon, self.epsilon)
            delta = (delta * mask).detach()
            delta.requires_grad_(True)

            fixed_idx = self._stable_fixed_idx(image_id=image_id, target_safe=target_safe)
            best_delta = None
            best_loss = float("inf")
            best_meta = None
            best_layer_stats = None
            best_target_bundle = None
            target_bundle = None
            target_bundle_meta = None
            best_contrastive_stats = None
            best_tc_stats = None

            # V2: Pre-extract clean source tokens (detached) for transport contrastive push term
            src_orig_per_layer = {}
            if self.enable_transport_contrastive:
                with torch.no_grad():
                    clean_views = self.model.get_attack_token_views(
                        pixel_values.to(self.torch_dtype),
                        layer_spec=self.layer_spec,
                        return_coords=True,
                    )
                    for cv in clean_views:
                        src_tok_orig, _, _ = self._select_src_tokens(cv, pixel_box)
                        src_orig_per_layer[cv.layer_name] = src_tok_orig.detach()

            tgt_text_anchor = None
            src_text_anchor = None
            if self.enable_contrastive_margin:
                tgt_text_anchor = self._build_text_anchor(target_name)
                src_text_anchor = self._build_text_anchor(source_name)
                if tgt_text_anchor.shape[-1] != src_text_anchor.shape[-1]:
                    raise RuntimeError(
                        f"Text anchor dim mismatch: target={tuple(tgt_text_anchor.shape)} source={tuple(src_text_anchor.shape)}"
                    )

            for _ in range(self.iters):
                x_adv_pix = (x_pix + delta).clamp(0, 1)
                pv_adv = (x_adv_pix - self.mean) / self.std

                views = self.model.get_attack_token_views(
                    pv_adv.to(self.torch_dtype),
                    layer_spec=self.layer_spec,
                    # Always request coords so source token selection is bbox-based
                    # in both feature-only and feature+coord modes.
                    return_coords=True,
                )
                if not views:
                    raise RuntimeError("No attack token views returned by model adapter.")
                weights = self._layer_weights(len(views))
                layer_names = [v.layer_name for v in views]

                if (target_bundle is None) or (self.proto_mode == "random_each_iter"):
                    target_bundle, target_bundle_meta = self.bank.sample_tokens_for_layers(
                        cat_safe_name=target_safe,
                        layer_names=layer_names,
                        device=self.device,
                        max_obj_tokens=self.max_obj_tokens,
                        mode=self.proto_mode,
                        fixed_idx=fixed_idx if self.proto_mode == "fixed" else None,
                    )

                total_loss = None
                layer_stats = []
                layer_reprs = []
                contrastive_stats = None
                tc_stats = None
                for w, view in zip(weights, views):
                    src_tokens, src_coords, idx = self._select_src_tokens(view, pixel_box)
                    src_repr = F.normalize(src_tokens.mean(dim=0).float(), p=2, dim=0)
                    layer_reprs.append((float(w), src_repr, view.layer_name))
                    if view.layer_name not in target_bundle:
                        raise RuntimeError(
                            f"Target bundle missing layer '{view.layer_name}'. "
                            f"Available={list(target_bundle.keys())}"
                        )
                    target_tokens, target_coords, proto_meta = target_bundle[view.layer_name]
                    target_bbox = proto_meta.get("bbox_proc_est", None)
                    n = src_tokens.shape[0]
                    m = target_tokens.shape[0]
                    a = torch.full((n,), 1.0 / n, device=self.device, dtype=torch.float32)
                    b = torch.full((m,), 1.0 / m, device=self.device, dtype=torch.float32)

                    C = pairwise_cost_cosine(src_tokens.float(), target_tokens.float())
                    use_coord = (
                        self.ot_mode == "feature+coord"
                        and src_coords is not None
                        and target_coords is not None
                        and target_bbox is not None
                    )
                    if use_coord:
                        src_rel = normalize_rel_coords(src_coords.float(), pixel_box)
                        tgt_rel = normalize_rel_coords(target_coords.float(), target_bbox)
                        C = C + self.coord_weight * pairwise_cost_coord(src_rel, tgt_rel)

                    need_plan = self.enable_transport_contrastive
                    ot_result = uot_sinkhorn_loss(
                        C=C,
                        a=a,
                        b=b,
                        eps=self.eps_ot,
                        tau=self.tau,
                        iters=self.sinkhorn_iters,
                        return_plan=need_plan,
                    )
                    if need_plan:
                        layer_loss, Pi = ot_result
                    else:
                        layer_loss = ot_result

                    weighted = w * layer_loss
                    total_loss = weighted if total_loss is None else total_loss + weighted

                    # V2: Transport-weighted contrastive coupling
                    if self.enable_transport_contrastive and view.layer_name in src_orig_per_layer:
                        src_orig = src_orig_per_layer[view.layer_name]
                        # Align token counts (src may differ slightly across iters due to rounding)
                        n_orig = src_orig.shape[0]
                        n_cur = src_tokens.shape[0]
                        if n_orig != n_cur:
                            min_n = min(n_orig, n_cur)
                            src_orig_aligned = src_orig[:min_n]
                            src_cur_aligned = src_tokens[:min_n]
                            Pi_aligned = Pi[:min_n, :]
                        else:
                            src_orig_aligned = src_orig
                            src_cur_aligned = src_tokens
                            Pi_aligned = Pi
                        tc_loss = transport_contrastive_loss(
                            src=src_cur_aligned.float(),
                            tgt=target_tokens.float(),
                            src_orig=src_orig_aligned.float(),
                            Pi=Pi_aligned,
                            alpha_push=self.tc_alpha_push,
                        )
                        total_loss = total_loss + w * self.tc_weight * tc_loss
                        if tc_stats is None:
                            tc_stats = {"layers": [], "total_tc_loss": 0.0}
                        tc_stats["layers"].append(view.layer_name)
                        tc_stats["total_tc_loss"] += float(tc_loss.item())

                    layer_stats.append(
                        {
                            "layer_name": view.layer_name,
                            "target_layer_resolved": proto_meta.get("resolved_layer", None),
                            "target_proto_path": proto_meta.get("proto_path", None),
                            "weight": float(w),
                            "src_tokens": int(n),
                            "tgt_tokens": int(m),
                            "coord_used": bool(use_coord),
                            "layer_loss": float(layer_loss.item()),
                        }
                    )

                if self.enable_contrastive_margin:
                    txt_dim = int(tgt_text_anchor.shape[-1])
                    compatible = [(lw, rep, lname) for (lw, rep, lname) in layer_reprs if int(rep.shape[-1]) == txt_dim]
                    if compatible:
                        wsum = sum(lw for lw, _, _ in compatible)
                        agg_repr = None
                        used_layers = []
                        for lw, rep, lname in compatible:
                            ww = float(lw) / max(float(wsum), 1e-12)
                            used_layers.append(str(lname))
                            agg_repr = rep * ww if agg_repr is None else (agg_repr + rep * ww)
                        agg_repr = F.normalize(agg_repr, p=2, dim=0)
                        sim_tgt = F.cosine_similarity(agg_repr.unsqueeze(0), tgt_text_anchor.unsqueeze(0), dim=-1).squeeze(0)
                        sim_src = F.cosine_similarity(agg_repr.unsqueeze(0), src_text_anchor.unsqueeze(0), dim=-1).squeeze(0)
                        contrastive_loss = F.relu(sim_src - sim_tgt + self.contrastive_margin)
                        total_loss = total_loss + self.contrastive_weight * contrastive_loss
                        contrastive_stats = {
                            "loss": float(contrastive_loss.item()),
                            "sim_target": float(sim_tgt.item()),
                            "sim_source": float(sim_src.item()),
                            "used_layers": used_layers,
                            "text_dim": int(txt_dim),
                        }
                    else:
                        contrastive_stats = {
                            "loss": 0.0,
                            "sim_target": None,
                            "sim_source": None,
                            "used_layers": [],
                            "text_dim": int(txt_dim),
                            "skipped": True,
                        }

                grad = torch.autograd.grad(total_loss, delta, retain_graph=False, create_graph=False)[0]
                with torch.no_grad():
                    grad = grad.sign() * mask
                    delta.data = delta.data - self.alpha * grad
                    delta.data.clamp_(-self.epsilon, self.epsilon)

                loss_val = float(total_loss.item())
                if loss_val < best_loss:
                    best_loss = loss_val
                    best_delta = delta.detach().clone()
                    best_layer_stats = layer_stats
                    best_contrastive_stats = contrastive_stats
                    best_tc_stats = tc_stats
                    best_meta = {
                        "sample_stem": (target_bundle_meta or {}).get("sample_stem", None),
                        "resolved_layers": (target_bundle_meta or {}).get("resolved_layers", {}),
                    }
                    best_target_bundle = {}
                    for lname, (_, __, lmeta) in target_bundle.items():
                        best_target_bundle[lname] = {
                            "proto_path": lmeta.get("proto_path", None),
                            "bbox_proc_est": lmeta.get("bbox_proc_est", None),
                            "num_tokens_all": lmeta.get("num_tokens_all", None),
                            "num_tokens_sel": lmeta.get("num_tokens_sel", None),
                            "resolved_layer": lmeta.get("resolved_layer", None),
                        }
                    best_meta.update(
                        {
                            "image_id": int(image_id),
                            "target_name": target_name,
                            "target_safe": target_safe,
                            "pixel_box": [float(x) for x in pixel_box],
                            "best_loss": float(best_loss),
                            "layer_spec": self.layer_spec,
                            "layer_weights": [float(w) for w in weights],
                            "ot_mode": self.ot_mode,
                            "coord_weight": float(self.coord_weight),
                            "iters": int(self.iters),
                            "contrastive_enabled": bool(self.enable_contrastive_margin),
                            "contrastive_weight": float(self.contrastive_weight),
                            "contrastive_margin": float(self.contrastive_margin),
                            "transport_contrastive_enabled": bool(self.enable_transport_contrastive),
                            "tc_weight": float(self.tc_weight),
                            "tc_alpha_push": float(self.tc_alpha_push),
                        }
                    )

            save_dir_noise = save_path / "noises"
            save_dir_img = save_path / "adv_images"
            save_dir_meta = save_path / "meta"
            save_dir_noise.mkdir(parents=True, exist_ok=True)
            save_dir_img.mkdir(parents=True, exist_ok=True)
            save_dir_meta.mkdir(parents=True, exist_ok=True)

            noise_path = save_dir_noise / f"{str(image_id).zfill(12)}.npy"
            img_path = save_dir_img / f"{str(image_id).zfill(12)}.png"
            meta_path = save_dir_meta / f"{str(image_id).zfill(12)}.json"

            delta_norm = best_delta / self.std
            np.save(noise_path, delta_norm.detach().cpu().numpy().astype(np.float16))

            x_adv_pix_best = (x_pix + best_delta).clamp(0, 1)[0]
            tensor01_to_pil(x_adv_pix_best).save(img_path)

            best_meta["layer_stats"] = best_layer_stats
            best_meta["target_bundle"] = best_target_bundle
            best_meta["contrastive_stats"] = best_contrastive_stats
            best_meta["transport_contrastive_stats"] = best_tc_stats
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(best_meta, f, indent=2, ensure_ascii=False)

            return True, None
        except Exception as e:
            error_msg = f"Error processing image {img_id}: {str(e)}\n{traceback.format_exc()}"
            return False, error_msg

    def train(self, output_dir: Path):
        failed_images = []
        processed_images = []
        pbar = tqdm(
            self.dataloader,
            total=len(self.dataloader),
            desc=f"Attack GPU{self.gpu_id}",
            dynamic_ncols=True,
        )
        for i, sample in enumerate(pbar):
            try:
                img_path = sample["image_path"][0]
                img = Image.open(img_path).convert("RGB")
                label = sample["label"]
                img_id = label["image_id"]
                success, error_msg = self.attack_one(img=img, img_id=img_id, label=label, save_path=output_dir)
                if success:
                    processed_images.append(int(unwrap_singleton(img_id)))
                    pbar.set_postfix(
                        ok=len(processed_images),
                        fail=len(failed_images),
                        refresh=False,
                    )
                else:
                    failed_images.append({"image_id": int(unwrap_singleton(img_id)), "error": error_msg})
                    print(f"GPU {self.gpu_id}: FAIL image_id={int(unwrap_singleton(img_id))}\n{error_msg}")
            except Exception as e:
                error_msg = f"Unexpected error: {str(e)}\n{traceback.format_exc()}"
                failed_images.append({"image_id": -1, "error": error_msg})
                print(f"GPU {self.gpu_id}: {error_msg}")

            self._save_progress(output_dir, processed_images, failed_images)
        pbar.close()
        return processed_images, failed_images

    def _save_progress(self, output_dir: Path, processed_images, failed_images):
        progress_dir = output_dir / f"gpu_{self.gpu_id}_progress"
        progress_dir.mkdir(exist_ok=True)
        with open(progress_dir / "processed_images.json", "w", encoding="utf-8") as f:
            json.dump(processed_images, f)
        with open(progress_dir / "failed_images.json", "w", encoding="utf-8") as f:
            json.dump(failed_images, f)


def parse_args():
    p = argparse.ArgumentParser("COTA: Contrastive Optimal Transport Attack")
    p.add_argument("--images_dir", type=str, required=True)
    p.add_argument("--labels_dir", type=str, required=True)
    p.add_argument("--sample_nums", type=int, default=1000)
    p.add_argument("--indices_path", type=str, default="")

    p.add_argument("--model_name", type=str, default="florence2")
    p.add_argument("--model_path", type=str, default="")
    p.add_argument("--processor_path", type=str, default="")
    p.add_argument("--num_gpus", type=int, default=1)

    p.add_argument("--bank_root", type=str, required=True)
    p.add_argument("--cache_classes", type=int, default=2)

    p.add_argument("--alpha", type=float, default=2 / 255)
    p.add_argument("--epsilon", type=float, default=8 / 255)
    p.add_argument("--iters", type=int, default=80)
    p.add_argument("--mask_pixels", type=lambda x: x.lower() == "true", default=True)

    p.add_argument("--sinkhorn_iters", type=int, default=30)
    p.add_argument("--eps_ot", type=float, default=0.05)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--max_obj_tokens", type=int, default=128)
    p.add_argument("--proto_mode", type=str, default="fixed", choices=["fixed", "random_each_iter"])
    p.add_argument("--layer_spec", type=str, default="last")
    p.add_argument("--layer_weights", type=str, default="")
    p.add_argument("--ot_mode", type=str, default="feature-only", choices=["feature-only", "feature+coord"])
    p.add_argument("--coord_weight", type=float, default=0.2)
    p.add_argument(
        "--enable_contrastive_margin",
        action="store_true",
        help="Enable CRAFT-style contrastive margin on top of OT loss.",
    )
    p.add_argument(
        "--contrastive_weight",
        type=float,
        default=1.0,
        help="Weight for contrastive margin term.",
    )
    p.add_argument(
        "--contrastive_margin",
        type=float,
        default=0.9,
        help="Margin value for max(0, sim_src - sim_tgt + margin).",
    )
    p.add_argument(
        "--enable_transport_contrastive",
        action="store_true",
        help="Enable V2 transport-weighted contrastive coupling loss.",
    )
    p.add_argument(
        "--tc_weight",
        type=float,
        default=1.0,
        help="Weight for transport contrastive loss (V2).",
    )
    p.add_argument(
        "--tc_alpha_push",
        type=float,
        default=0.5,
        help="Push-away weight in transport contrastive loss (V2).",
    )
    p.add_argument(
        "--allow_layer_mismatch",
        action="store_true",
        help="Allow multi-layer source with single-layer target bank (for transitional ablations only).",
    )

    p.add_argument("--output_base_dir", type=str, required=True)
    p.add_argument("--exp_tag", type=str, default="", help="Optional human-readable experiment tag for output naming.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def setup_gpu_process(rank, world_size, dataset, args, output_dir, sample_indices):
    try:
        torch.cuda.set_device(rank)
        module = importlib.import_module(f"models.{args.model_name}")
        model = load_model(
            device=f"cuda:{rank}",
            module=module,
            model_name=args.model_name,
            model_path=(args.model_path if args.model_path else None),
            processor_path=(args.processor_path if args.processor_path else None),
        )

        samples_per_gpu = len(sample_indices) // world_size
        start_idx = rank * samples_per_gpu
        end_idx = start_idx + samples_per_gpu if rank != world_size - 1 else len(sample_indices)

        trainer = Trainer(
            model=model,
            dataset=dataset,
            gpu_id=rank,
            bank_root=args.bank_root,
            alpha=args.alpha,
            epsilon=args.epsilon,
            iters=args.iters,
            sinkhorn_iters=args.sinkhorn_iters,
            eps_ot=args.eps_ot,
            tau=args.tau,
            max_obj_tokens=args.max_obj_tokens,
            layer_spec=args.layer_spec,
            layer_weights=args.layer_weights,
            ot_mode=args.ot_mode,
            coord_weight=args.coord_weight,
            enable_contrastive_margin=args.enable_contrastive_margin,
            contrastive_weight=args.contrastive_weight,
            contrastive_margin=args.contrastive_margin,
            enable_transport_contrastive=args.enable_transport_contrastive,
            tc_weight=args.tc_weight,
            tc_alpha_push=args.tc_alpha_push,
            allow_layer_mismatch=args.allow_layer_mismatch,
            proto_mode=args.proto_mode,
            mask_pixels=args.mask_pixels,
            seed=args.seed,
            model_name=args.model_name,
            cache_classes=args.cache_classes,
        )
        trainer.setup_data(sample_indices, start_idx, end_idx)
        return trainer.train(output_dir=output_dir)
    except Exception as e:
        print(f"Error in GPU {rank}: {str(e)}\n{traceback.format_exc()}")
        return [], [{"error": str(e)}]


def main():
    args = parse_args()
    set_seed(args.seed)

    dataset = CrossVLAD_Dataset(images_dir=args.images_dir, labels_dir=args.labels_dir)
    if args.indices_path:
        idx_path = Path(args.indices_path)
        if not idx_path.exists():
            raise FileNotFoundError(f"indices_path not found: {idx_path}")
        loaded = np.load(idx_path)
        all_indices = np.asarray(loaded, dtype=np.int64).reshape(-1)
        if all_indices.size == 0:
            raise ValueError(f"indices_path is empty: {idx_path}")
        if args.sample_nums > 0 and args.sample_nums < all_indices.size:
            all_indices = all_indices[: args.sample_nums]
        if args.sample_nums > all_indices.size:
            raise ValueError(
                f"sample_nums={args.sample_nums} > indices count={all_indices.size} from {idx_path}"
            )
    else:
        if args.sample_nums > len(dataset):
            raise ValueError(f"sample_nums={args.sample_nums} exceeds dataset size={len(dataset)}")
        rng = np.random.default_rng(args.seed)
        all_indices = rng.choice(len(dataset), args.sample_nums, replace=False).astype(np.int64)

    if np.any(all_indices < 0) or np.any(all_indices >= len(dataset)):
        raise ValueError("indices contain out-of-range values for dataset.")
    if len(np.unique(all_indices)) != len(all_indices):
        raise ValueError("indices contain duplicates.")

    timestamp = datetime.now().strftime("%m%d_%H%M%S")
    auto_tag = (
        f"s{len(all_indices)}"
        f"_ls{safe_tag(args.layer_spec)}"
        f"_ot{safe_tag(args.ot_mode)}"
        f"_cw{fmt_float_tag(args.coord_weight)}"
        f"_cm{int(bool(args.enable_contrastive_margin))}"
        f"_cmw{fmt_float_tag(args.contrastive_weight)}"
        f"_cmm{fmt_float_tag(args.contrastive_margin)}"
        f"_eo{fmt_float_tag(args.eps_ot)}"
        f"_ta{fmt_float_tag(args.tau)}"
        f"_si{int(args.sinkhorn_iters)}"
        f"_mt{int(args.max_obj_tokens)}"
        f"_sd{int(args.seed)}"
    )
    tag = safe_tag(args.exp_tag) if args.exp_tag else auto_tag
    out_dir = Path(args.output_base_dir) / f"cota_{args.model_name}_eps{args.epsilon}_T{args.iters}_{tag}_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "selected_indices.npy", all_indices)
    with open(out_dir / "args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    run_card = {
        "created_at": datetime.now().isoformat(),
        "method": "COTA",
        "model_name": args.model_name,
        "model_path": args.model_path,
        "processor_path": args.processor_path,
        "images_dir": args.images_dir,
        "labels_dir": args.labels_dir,
        "sample_nums": args.sample_nums,
        "sample_nums_effective": int(len(all_indices)),
        "indices_path": args.indices_path,
        "indices_sha1": indices_sha1(all_indices),
        "exp_tag": args.exp_tag,
        "resolved_tag": tag,
        "seed": args.seed,
        "alpha": args.alpha,
        "epsilon": args.epsilon,
        "iters": args.iters,
        "sinkhorn_iters": args.sinkhorn_iters,
        "eps_ot": args.eps_ot,
        "tau": args.tau,
        "layer_spec": args.layer_spec,
        "layer_weights": args.layer_weights,
        "ot_mode": args.ot_mode,
        "coord_weight": args.coord_weight,
        "enable_contrastive_margin": bool(args.enable_contrastive_margin),
        "contrastive_weight": args.contrastive_weight,
        "contrastive_margin": args.contrastive_margin,
        "enable_transport_contrastive": bool(args.enable_transport_contrastive),
        "tc_weight": args.tc_weight,
        "tc_alpha_push": args.tc_alpha_push,
        "allow_layer_mismatch": bool(args.allow_layer_mismatch),
        "bank_root": args.bank_root,
        "selected_indices_path": str(out_dir / "selected_indices.npy"),
    }
    with open(out_dir / "run_card.json", "w", encoding="utf-8") as f:
        json.dump(run_card, f, indent=2, ensure_ascii=False)

    os.system(f"cp {__file__} {out_dir}/")

    torch.multiprocessing.spawn(
        setup_gpu_process,
        args=(args.num_gpus, dataset, args, out_dir, all_indices),
        nprocs=args.num_gpus,
        join=True,
    )


if __name__ == "__main__":
    main()
