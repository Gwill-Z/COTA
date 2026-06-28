import json
import math
import os
import re
from difflib import SequenceMatcher
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from utils.attack_tokens import AttackTokenView
from utils.eval_model import BaseEvalModel


COCO_CATEGORY_NAMES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]


def _optional_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    ivalue = int(value)
    return ivalue if ivalue > 0 else None


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}

COCO_CATEGORY_PROMPT_TEXT = ", ".join(COCO_CATEGORY_NAMES)


def _parse_layer_tags(layer_spec: str) -> List[str]:
    tags = [x.strip() for x in str(layer_spec).split(",") if x.strip()]
    return tags if tags else ["last"]


def _token_centers_grid(grid_h: int, grid_w: int, image_h: int, image_w: int, device: torch.device) -> torch.Tensor:
    xs = (torch.arange(grid_w, device=device) + 0.5) * (image_w / grid_w)
    ys = (torch.arange(grid_h, device=device) + 0.5) * (image_h / grid_h)
    xv, yv = torch.meshgrid(xs, ys, indexing="xy")
    return torch.stack([xv.reshape(-1), yv.reshape(-1)], dim=-1)


def _clamp_box_xyxy(box: List[float], w: int, h: int) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    x1 = max(0.0, min(x1, float(w - 1)))
    y1 = max(0.0, min(y1, float(h - 1)))
    x2 = max(0.0, min(x2, float(w - 1)))
    y2 = max(0.0, min(y2, float(h - 1)))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def _xywh_to_xyxy(bbox_xywh: List[float]) -> List[float]:
    x, y, w, h = [float(v) for v in bbox_xywh]
    return [x, y, x + w, y + h]


def _extract_json_like(text: str) -> Optional[Any]:
    if not text:
        return None
    raw = text.strip()
    raw = re.sub(r"^```(?:json)?", "", raw, flags=re.IGNORECASE).strip()
    raw = re.sub(r"```$", "", raw).strip()

    candidates = []
    start_obj = raw.find("{")
    end_obj = raw.rfind("}")
    if start_obj >= 0 and end_obj > start_obj:
        candidates.append(raw[start_obj : end_obj + 1])
    start_arr = raw.find("[")
    end_arr = raw.rfind("]")
    if start_arr >= 0 and end_arr > start_arr:
        candidates.append(raw[start_arr : end_arr + 1])
    candidates.append(raw)

    for cand in candidates:
        try:
            return json.loads(cand)
        except Exception:
            continue
    return None


def _extract_first_bbox(text: str, image_w: int, image_h: int) -> Optional[List[float]]:
    if not text:
        return None

    obj = _extract_json_like(text)
    if isinstance(obj, dict):
        for key in ("bbox_2d", "bbox", "box", "xyxy"):
            val = obj.get(key, None)
            if isinstance(val, (list, tuple)) and len(val) == 4:
                return _clamp_box_xyxy([float(x) for x in val], image_w, image_h)
        for key in ("result", "prediction", "object"):
            val = obj.get(key, None)
            if isinstance(val, dict):
                box = _extract_first_bbox(json.dumps(val), image_w=image_w, image_h=image_h)
                if box is not None:
                    return box
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                box = _extract_first_bbox(json.dumps(item), image_w=image_w, image_h=image_h)
                if box is not None:
                    return box

    m = re.search(
        r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
        text,
    )
    if m:
        box = [float(m.group(i)) for i in range(1, 5)]
        return _clamp_box_xyxy(box, image_w, image_h)
    return None


def _smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> Tuple[int, int]:
    if height < factor or width < factor:
        raise ValueError(f"height={height} or width={width} is smaller than factor={factor}")
    if max(height, width) / max(min(height, width), 1) > 200:
        raise ValueError(f"Aspect ratio too large: h={height}, w={width}")

    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


class LocalQwenImageProcessor:
    def __init__(
        self,
        image_mean: List[float],
        image_std: List[float],
        min_pixels: int,
        max_pixels: int,
        patch_size: int,
        temporal_patch_size: int,
        merge_size: int,
    ) -> None:
        self.image_mean = [float(x) for x in image_mean]
        self.image_std = [float(x) for x in image_std]
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)
        self.patch_size = int(patch_size)
        self.temporal_patch_size = int(temporal_patch_size)
        self.merge_size = int(merge_size)

    @classmethod
    def from_preprocessor_config(cls, config_path: str) -> "LocalQwenImageProcessor":
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        return cls(
            image_mean=cfg.get("image_mean", [0.48145466, 0.4578275, 0.40821073]),
            image_std=cfg.get("image_std", [0.26862954, 0.26130258, 0.27577711]),
            min_pixels=cfg.get("min_pixels", 56 * 56),
            max_pixels=cfg.get("max_pixels", 28 * 28 * 1280),
            patch_size=cfg.get("patch_size", 14),
            temporal_patch_size=cfg.get("temporal_patch_size", 2),
            merge_size=cfg.get("merge_size", 2),
        )

    def smart_resize(self, image_h: int, image_w: int) -> Tuple[int, int]:
        return _smart_resize(
            height=image_h,
            width=image_w,
            factor=self.patch_size * self.merge_size,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )

    def preprocess_image(
        self,
        image: Image.Image,
        device: str,
        dtype: torch.dtype,
        bbox_xywh: Optional[List[float]] = None,
    ) -> Tuple[torch.Tensor, Optional[List[float]], Dict[str, Any]]:
        image = image.convert("RGB")
        orig_w, orig_h = image.size
        proc_h, proc_w = self.smart_resize(orig_h, orig_w)

        arr = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
        tensor = F.interpolate(tensor, size=(proc_h, proc_w), mode="bilinear", align_corners=False)

        mean = torch.tensor(self.image_mean, dtype=dtype, device=device).view(1, 3, 1, 1)
        std = torch.tensor(self.image_std, dtype=dtype, device=device).view(1, 3, 1, 1)
        pixel_values = (tensor - mean) / std

        proc_bbox = None
        if bbox_xywh is not None:
            x1, y1, x2, y2 = _xywh_to_xyxy(bbox_xywh)
            sx = proc_w / max(orig_w, 1)
            sy = proc_h / max(orig_h, 1)
            proc_bbox = _clamp_box_xyxy([x1 * sx, y1 * sy, x2 * sx, y2 * sy], proc_w, proc_h)

        grid_h = proc_h // self.patch_size
        grid_w = proc_w // self.patch_size
        merged_h = grid_h // self.merge_size
        merged_w = grid_w // self.merge_size
        meta = {
            "orig_hw": (orig_h, orig_w),
            "proc_hw": (proc_h, proc_w),
            "grid_thw": (1, grid_h, grid_w),
            "merged_grid_hw": (merged_h, merged_w),
        }
        return pixel_values, proc_bbox, meta

    def normalized_pixels_to_patches(
        self,
        pixel_values: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        if pixel_values.dim() != 4 or pixel_values.shape[0] != 1:
            raise RuntimeError(f"Expected pixel_values [1,3,H,W], got {tuple(pixel_values.shape)}")

        _, channel, proc_h, proc_w = pixel_values.shape
        if proc_h % (self.patch_size * self.merge_size) != 0 or proc_w % (self.patch_size * self.merge_size) != 0:
            raise RuntimeError(
                f"Qwen processed size must be divisible by patch_size*merge_size={self.patch_size * self.merge_size}, "
                f"got {(proc_h, proc_w)}"
            )

        frames = pixel_values.squeeze(0).unsqueeze(0)
        if frames.shape[0] == 1:
            frames = frames.repeat(self.temporal_patch_size, 1, 1, 1)

        grid_t = frames.shape[0] // self.temporal_patch_size
        grid_h = proc_h // self.patch_size
        grid_w = proc_w // self.patch_size

        patches = frames.reshape(
            grid_t,
            self.temporal_patch_size,
            channel,
            grid_h // self.merge_size,
            self.merge_size,
            self.patch_size,
            grid_w // self.merge_size,
            self.merge_size,
            self.patch_size,
        )
        patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).contiguous()
        flat = patches.reshape(
            grid_t * grid_h * grid_w,
            channel * self.temporal_patch_size * self.patch_size * self.patch_size,
        )
        image_grid_thw = torch.tensor([[grid_t, grid_h, grid_w]], device=pixel_values.device, dtype=torch.long)
        meta = {
            "proc_hw": (proc_h, proc_w),
            "grid_thw": (grid_t, grid_h, grid_w),
            "merged_grid_hw": (grid_h // self.merge_size, grid_w // self.merge_size),
        }
        return flat, image_grid_thw, meta

    def expand_prompt_with_image_tokens(self, text: str, image_grid_thw: torch.Tensor) -> str:
        if "<|image_pad|>" not in text:
            return text
        grid = image_grid_thw[0].tolist()
        merge_length = self.merge_size ** 2
        image_token_count = int(grid[0] * grid[1] * grid[2] // merge_length)
        expanded = text.replace("<|image_pad|>", "<|placeholder|>" * image_token_count, 1)
        return expanded.replace("<|placeholder|>", "<|image_pad|>")


class EvalModel(BaseEvalModel):
    """
    Qwen2.5-VL wrapper with local image preprocessing so attack code does not rely
    on the official Qwen processor implementation at runtime.
    """

    def __init__(self, model_args: Dict):
        assert (
            "model_path" in model_args
            and "processor_path" in model_args
            and "device" in model_args
        ), "Qwen2.5-VL requires model_path, processor_path, and device"

        self.model_args = model_args
        self.model_path = str(model_args["model_path"])
        self.processor_path = str(model_args["processor_path"])
        self.device = model_args["device"]
        self.torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.attn_implementation = str(model_args.get("attn_implementation", "sdpa"))
        self.attack_feature_source = str(model_args.get("attack_feature_source", "vision_stack"))
        self.region_mode = str(model_args.get("region_mode", "text_bbox")).strip().lower()
        self.od_prompt_mode = str(model_args.get("od_prompt_mode", "basic")).strip().lower()
        self.open_vocab_prompt_mode = str(model_args.get("open_vocab_prompt_mode", "basic")).strip().lower()
        if self.region_mode not in {"text_bbox", "crop"}:
            raise ValueError(f"Unsupported region_mode={self.region_mode}. Expected one of: text_bbox, crop")
        if self.od_prompt_mode not in {"basic", "tight_v1", "tight_v2"}:
            raise ValueError(
                f"Unsupported od_prompt_mode={self.od_prompt_mode}. Expected one of: basic, tight_v1, tight_v2"
            )
        if self.open_vocab_prompt_mode not in {"basic", "tight_v1", "tight_v2"}:
            raise ValueError(
                "Unsupported open_vocab_prompt_mode="
                f"{self.open_vocab_prompt_mode}. Expected one of: basic, tight_v1, tight_v2"
            )

        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.processor_path,
            local_files_only=True,
            trust_remote_code=True,
        )
        self.tokenizer.padding_side = "left"

        preprocessor_cfg = f"{self.processor_path}/preprocessor_config.json"
        self.image_processor = LocalQwenImageProcessor.from_preprocessor_config(preprocessor_cfg)
        qwen_min_pixels = _optional_int(model_args.get("qwen_min_pixels", os.getenv("QWEN_MIN_PIXELS", "")))
        qwen_max_pixels = _optional_int(model_args.get("qwen_max_pixels", os.getenv("QWEN_MAX_PIXELS", "")))
        if qwen_min_pixels is not None:
            self.image_processor.min_pixels = qwen_min_pixels
        if qwen_max_pixels is not None:
            self.image_processor.max_pixels = qwen_max_pixels
        if self.image_processor.max_pixels < self.image_processor.min_pixels:
            raise ValueError(
                f"Qwen max_pixels={self.image_processor.max_pixels} < min_pixels={self.image_processor.min_pixels}"
            )
        self.qwen_min_pixels = int(self.image_processor.min_pixels)
        self.qwen_max_pixels = int(self.image_processor.max_pixels)
        self.gradient_checkpointing = _truthy(
            model_args.get("qwen_gradient_checkpointing", os.getenv("QWEN_GRADIENT_CHECKPOINTING", "0"))
        )
        self.processor = SimpleNamespace(image_processor=self.image_processor, tokenizer=self.tokenizer)

        try:
            from transformers import Qwen2_5_VLForConditionalGeneration  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "Qwen2.5-VL model class is unavailable in the current transformers environment. "
                "Please install a transformers version that supports `Qwen2_5_VLForConditionalGeneration`."
            ) from e

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_path,
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=self.torch_dtype,
            attn_implementation=self.attn_implementation,
        )
        self.model.to(self.device)
        # Freeze model parameters: attacks optimize the input image, not model weights.
        # This materially reduces memory pressure for 7B models on 24 GB GPUs.
        self.model.requires_grad_(False)
        if self.gradient_checkpointing:
            if hasattr(self.model, "gradient_checkpointing_enable"):
                self.model.gradient_checkpointing_enable()
            if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
                self.model.config.use_cache = False
        self.model.eval()

        self._last_pixel_meta: Optional[Dict[str, Any]] = None

    def convert_bbox(self, bbox_xywh, orig_size, target_size):
        orig_w, orig_h = orig_size
        target_w, target_h = target_size
        x, y, w, h = bbox_xywh
        sx = target_w / max(orig_w, 1)
        sy = target_h / max(orig_h, 1)
        return _clamp_box_xyxy([x * sx, y * sy, (x + w) * sx, (y + h) * sy], target_w, target_h)

    def get_pixel_values(self, image: Image.Image, bbox=None):
        pixel_values, proc_bbox, meta = self.image_processor.preprocess_image(
            image=image,
            device=self.device,
            dtype=self.torch_dtype,
            bbox_xywh=bbox,
        )
        self._last_pixel_meta = meta
        return pixel_values, proc_bbox

    def get_patch_indices(self, pixel_box):
        if self._last_pixel_meta is None:
            raise RuntimeError("get_patch_indices() called before get_pixel_values().")
        proc_h, proc_w = self._last_pixel_meta["proc_hw"]
        grid_h, grid_w = self._last_pixel_meta["merged_grid_hw"]
        n = grid_h * grid_w
        if pixel_box is None:
            return torch.arange(n, device=self.device, dtype=torch.long)
        centers = _token_centers_grid(grid_h, grid_w, proc_h, proc_w, device=torch.device(self.device))
        x1, y1, x2, y2 = [float(v) for v in pixel_box]
        mask = (centers[:, 0] >= x1) & (centers[:, 0] <= x2) & (centers[:, 1] >= y1) & (centers[:, 1] <= y2)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(1).long()
        if idx.numel() < 4:
            idx = torch.arange(n, device=self.device, dtype=torch.long)
        return idx

    def get_mask(self, pixel_box, pixel_values: torch.Tensor):
        if pixel_box is None:
            return torch.ones_like(pixel_values)
        h = int(pixel_values.shape[-2])
        w = int(pixel_values.shape[-1])
        x1, y1, x2, y2 = [float(v) for v in pixel_box]
        x1i = int(max(0, min(w - 1, round(x1))))
        y1i = int(max(0, min(h - 1, round(y1))))
        x2i = int(max(0, min(w - 1, round(x2))))
        y2i = int(max(0, min(h - 1, round(y2))))
        if x2i < x1i:
            x1i, x2i = x2i, x1i
        if y2i < y1i:
            y1i, y2i = y2i, y1i
        m = torch.zeros_like(pixel_values)
        m[:, :, y1i : y2i + 1, x1i : x2i + 1] = 1.0
        return m

    def _resolve_layer_indices(self, layer_spec: str, num_layers: int) -> List[Tuple[str, int]]:
        req = [x.strip() for x in str(layer_spec).split(",") if x.strip()]
        if not req:
            req = ["last"]
        out = []
        for tag in req:
            low = tag.lower()
            if low == "last":
                out.append((tag, num_layers - 1))
            elif low == "early":
                out.append((tag, max(0, num_layers // 4)))
            elif low == "mid":
                out.append((tag, max(0, num_layers // 2)))
            elif low == "late":
                out.append((tag, max(0, (num_layers * 3) // 4)))
            else:
                idx = int(tag)
                if idx < 0:
                    idx = num_layers + idx
                idx = max(0, min(num_layers - 1, idx))
                out.append((tag, idx))
        return out

    def _encode_visual(
        self,
        pixel_values: torch.Tensor,
        capture_hidden_states: bool,
    ) -> Dict[str, Any]:
        visual = getattr(self.model, "visual", None)
        if visual is None:
            # For Qwen2_5_VLForConditionalGeneration wrapper: visual is under .model.visual
            visual = getattr(getattr(self.model, "model", None), "visual", None)
        if visual is None or not hasattr(visual, "blocks"):
            raise RuntimeError("Qwen2.5-VL model does not expose `model.visual.blocks`; cannot build attack token views.")

        patch_inputs, image_grid_thw, meta = self.image_processor.normalized_pixels_to_patches(pixel_values)
        patch_inputs = patch_inputs.to(device=self.device, dtype=self.torch_dtype)
        image_grid_thw = image_grid_thw.to(device=self.device)

        if not capture_hidden_states:
            out = visual(patch_inputs, grid_thw=image_grid_thw)
            # pooler_output = post-merger (3584d, merged tokens); last_hidden_state = pre-merger (1280d)
            if hasattr(out, "pooler_output") and out.pooler_output is not None:
                last = out.pooler_output  # [N_merged, 3584]
            elif hasattr(out, "last_hidden_state"):
                last = out.last_hidden_state
            elif isinstance(out, torch.Tensor):
                last = out
            else:
                last = out[0]
            if last.dim() == 2:
                last = last.unsqueeze(0)
            return {
                "patch_inputs": patch_inputs,
                "image_grid_thw": image_grid_thw,
                "meta": meta,
                "hidden_states": [last],
            }

        stage_outputs: List[Optional[torch.Tensor]] = [None] * len(visual.blocks)
        handles = []

        def _make_hook(i: int):
            def _hook(_module, _inputs, output):
                x = output
                if isinstance(x, (tuple, list)) and len(x) > 0:
                    x = x[0]
                if isinstance(x, torch.Tensor):
                    stage_outputs[i] = x
            return _hook

        for i, block in enumerate(visual.blocks):
            handles.append(block.register_forward_hook(_make_hook(i)))
        try:
            out = visual(patch_inputs, grid_thw=image_grid_thw)
        finally:
            for h in handles:
                h.remove()

        # Intermediate layers: pre-merger (1280d); last layer: post-merger (3584d)
        hs = [x.unsqueeze(0) for x in stage_outputs if isinstance(x, torch.Tensor)]
        # Append post-merger output as the "last" layer
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            last = out.pooler_output
        elif hasattr(out, "last_hidden_state"):
            last = out.last_hidden_state
        elif isinstance(out, torch.Tensor):
            last = out
        else:
            last = out[0]
        if isinstance(last, torch.Tensor):
            hs.append(last.unsqueeze(0) if last.dim() == 2 else last)
        return {
            "patch_inputs": patch_inputs,
            "image_grid_thw": image_grid_thw,
            "meta": meta,
            "hidden_states": hs,
        }

    def get_image_features(self, pixel_values):
        encoded = self._encode_visual(pixel_values, capture_hidden_states=False)
        return encoded["hidden_states"][-1]

    def get_text_embeds(self, text):
        if isinstance(text, list):
            prompts = [str(x) for x in text]
        else:
            prompts = [str(text)]
        toks = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=128)
        input_ids = toks["input_ids"].to(self.device)
        embeds = self.model.get_input_embeddings()(input_ids)
        return embeds.to(self.device, self.torch_dtype)

    def get_attack_token_views(
        self,
        pixel_values,
        layer_spec: str = "last",
        return_coords: bool = True,
    ) -> List[AttackTokenView]:
        req_tags = _parse_layer_tags(layer_spec)
        capture = len(req_tags) > 1 or self.attack_feature_source.lower() == "vision_stack"
        encoded = self._encode_visual(pixel_values, capture_hidden_states=capture)
        stack = encoded["hidden_states"]
        image_grid_thw = encoded["image_grid_thw"][0].tolist()
        grid_t, grid_h, grid_w = int(image_grid_thw[0]), int(image_grid_thw[1]), int(image_grid_thw[2])
        if grid_t != 1:
            raise RuntimeError(f"Expected single-image grid_t=1, got {grid_t}")

        layer_pairs = self._resolve_layer_indices(layer_spec=layer_spec, num_layers=len(stack))
        if len(req_tags) > 1:
            uniq = {idx for _, idx in layer_pairs}
            if len(uniq) < len(req_tags):
                raise RuntimeError(
                    "Resolved repeated layer indices for multi-layer request. "
                    f"layer_spec={layer_spec}, num_layers={len(stack)}, resolved={layer_pairs}"
                )

        proc_h, proc_w = encoded["meta"]["proc_hw"]
        merged_h, merged_w = encoded["meta"]["merged_grid_hw"]

        views: List[AttackTokenView] = []
        last_idx = len(stack) - 1
        for req_name, idx in layer_pairs:
            feats = stack[idx]
            if feats.dim() == 2:
                feats = feats.unsqueeze(0)
            if feats.dim() != 3:
                raise RuntimeError(f"Expected [B,N,D] Qwen visual features, got {tuple(feats.shape)}")

            coords = None
            provenance: Dict[str, Any] = {}
            if idx == last_idx:
                grid_for_coords = (merged_h, merged_w)
                provenance["space"] = "merged_last"
            else:
                grid_for_coords = (grid_h, grid_w)
                provenance["space"] = "pre_merge"
            provenance["grid_hw"] = [int(grid_for_coords[0]), int(grid_for_coords[1])]
            provenance["image_grid_thw"] = [grid_t, grid_h, grid_w]
            provenance["merge_size"] = self.image_processor.merge_size

            if return_coords:
                coords = _token_centers_grid(
                    grid_h=grid_for_coords[0],
                    grid_w=grid_for_coords[1],
                    image_h=proc_h,
                    image_w=proc_w,
                    device=feats.device,
                )

            views.append(
                AttackTokenView(
                    layer_name=req_name,
                    tokens=feats,
                    coords=coords,
                    provenance=provenance,
                )
            )
        return views

    def _build_messages(self, prompt_text: str) -> List[Dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "<image>"},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

    def _prepare_generation_inputs(
        self,
        image: Image.Image,
        noise,
        prompt_text: str,
    ) -> Tuple[Dict[str, torch.Tensor], str]:
        pixel_values, _, _ = self.image_processor.preprocess_image(
            image=image,
            device=self.device,
            dtype=self.torch_dtype,
            bbox_xywh=None,
        )
        if noise is not None:
            noise_tensor = torch.from_numpy(noise).to(self.device, self.torch_dtype)
            if noise_tensor.shape != pixel_values.shape:
                raise RuntimeError(
                    f"Noise shape mismatch for Qwen inference: noise={tuple(noise_tensor.shape)} vs pixels={tuple(pixel_values.shape)}"
                )
            pixel_values = pixel_values + noise_tensor

        patch_inputs, image_grid_thw, _ = self.image_processor.normalized_pixels_to_patches(pixel_values)
        patch_inputs = patch_inputs.to(device=self.device, dtype=self.torch_dtype)
        image_grid_thw = image_grid_thw.to(device=self.device)

        messages = self._build_messages(prompt_text)
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        text = self.image_processor.expand_prompt_with_image_tokens(text, image_grid_thw)
        toks = self.tokenizer([text], return_tensors="pt", padding=True)
        inputs = {
            "input_ids": toks["input_ids"].to(self.device),
            "attention_mask": toks["attention_mask"].to(self.device),
            "pixel_values": patch_inputs,
            "image_grid_thw": image_grid_thw,
        }
        return inputs, text

    def _prepare_generation_inputs_from_pixels(
        self,
        pixel_values: torch.Tensor,
        prompt_text: str,
    ) -> Dict[str, torch.Tensor]:
        patch_inputs, image_grid_thw, _ = self.image_processor.normalized_pixels_to_patches(pixel_values)
        patch_inputs = patch_inputs.to(device=self.device, dtype=self.torch_dtype)
        image_grid_thw = image_grid_thw.to(device=self.device)

        messages = self._build_messages(prompt_text)
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        text = self.image_processor.expand_prompt_with_image_tokens(text, image_grid_thw)
        toks = self.tokenizer([text], return_tensors="pt", padding=True)
        return {
            "input_ids": toks["input_ids"].to(self.device),
            "attention_mask": toks["attention_mask"].to(self.device),
            "pixel_values": patch_inputs,
            "image_grid_thw": image_grid_thw,
        }

    def get_output_loss(
        self,
        pixel_values: torch.Tensor,
        target_text: str,
        image: Optional[Image.Image] = None,
        prompt_text: str = "Describe the image in one short sentence.",
    ):
        """Generation loss used by Attack-Bard style baselines.

        `pixel_values` is already normalized and may include adversarial delta.
        Labels are masked on the prompt tokens and active only on the target text.
        """
        del image  # Kept for compatibility with older baseline code.
        inputs = self._prepare_generation_inputs_from_pixels(pixel_values, prompt_text=prompt_text)
        target = str(target_text or "").strip()
        if not target:
            target = "object"
        eos = self.tokenizer.eos_token or ""
        target_toks = self.tokenizer(
            [target + eos],
            return_tensors="pt",
            add_special_tokens=False,
        )
        target_ids = target_toks["input_ids"].to(self.device)
        target_mask = target_toks["attention_mask"].to(self.device)

        input_ids = torch.cat([inputs["input_ids"], target_ids], dim=1)
        attention_mask = torch.cat([inputs["attention_mask"], target_mask], dim=1)
        labels = input_ids.clone()
        labels[:, : inputs["input_ids"].shape[1]] = -100

        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=inputs["pixel_values"],
            image_grid_thw=inputs["image_grid_thw"],
            labels=labels,
        )
        return out.loss

    def _decode_generated(self, generated_ids: torch.Tensor, input_ids: torch.Tensor) -> str:
        trimmed = generated_ids[:, input_ids.shape[1] :]
        return self.tokenizer.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

    def _generate_text(
        self,
        image: Image.Image,
        noise,
        prompt_text: str,
        max_new_tokens: int,
        num_beams: int = 1,
        length_penalty: float = 1.0,
    ) -> str:
        inputs, _ = self._prepare_generation_inputs(image=image, noise=noise, prompt_text=prompt_text)
        generated = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            length_penalty=length_penalty,
            do_sample=False,
        )
        return self._decode_generated(generated, inputs["input_ids"])

    def _to_pil_from_normalized(self, pixel_values: torch.Tensor) -> Image.Image:
        x = pixel_values.detach().float().cpu().clone()
        mean = torch.tensor(self.image_processor.image_mean).view(1, 3, 1, 1)
        std = torch.tensor(self.image_processor.image_std).view(1, 3, 1, 1)
        x = (x * std + mean).clamp(0, 1)
        arr = (x[0].permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
        return Image.fromarray(arr)

    def _build_mc_prompt(self, question: str, choices: List[str]) -> Tuple[str, List[str]]:
        labels = ["A", "B"] if len(choices) == 2 else ["A", "B", "C", "D"]
        lines = [question.strip().rstrip("?") + "?", "Choose exactly one option and answer with one letter only."]
        for lab, choice in zip(labels, choices):
            lines.append(f"{lab}. {choice}")
        lines.append(f"Return only one letter from: {', '.join(labels)}.")
        return "\n".join(lines), labels

    def _extract_choice_letter(self, text: str, labels: List[str]) -> Optional[str]:
        if not text:
            return None
        t = text.strip().upper()
        choices_regex = "".join(labels)
        m = re.search(rf"^\s*([{choices_regex}])\s*$", t)
        if m:
            return m.group(1)
        m = re.search(rf"^\s*([{choices_regex}])\s*[\.\)]\s*", t)
        if m:
            return m.group(1)
        m = re.search(rf"\b([{choices_regex}])\b", t)
        if m:
            return m.group(1)
        return None

    def _fallback_match_choice(self, text: str, choices: List[str], labels: List[str]) -> Optional[str]:
        best_idx = -1
        best_score = 0.0
        text_low = (text or "").strip().lower()
        for idx, choice in enumerate(choices):
            c0 = (choice or "").strip().lower()
            if not c0:
                continue
            score = SequenceMatcher(None, text_low, c0).ratio()
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx >= 0 and best_score >= 0.55:
            return labels[best_idx]
        return None

    def _normalize_detection_item(self, item: Dict[str, Any], image_w: int, image_h: int) -> Optional[Tuple[str, List[float]]]:
        if not isinstance(item, dict):
            return None
        label = item.get("label", item.get("name", item.get("category", "")))
        if not label:
            return None
        bbox = None
        for key in ("bbox_2d", "bbox", "box", "xyxy"):
            if key in item:
                val = item[key]
                if isinstance(val, (list, tuple)) and len(val) == 4:
                    bbox = _clamp_box_xyxy([float(x) for x in val], image_w, image_h)
                    break
        if bbox is None:
            return None
        return str(label).strip().lower(), bbox

    @torch.inference_mode()
    def infer_caption(self, image: Image.Image, noise, max_new_tokens: int = 128) -> str:
        prompt = "Describe the image in one short sentence."
        return self._generate_text(image=image, noise=noise, prompt_text=prompt, max_new_tokens=max_new_tokens)

    def _build_od_prompt(self, image: Image.Image) -> str:
        if self.od_prompt_mode == "basic":
            return (
                "Detect the main visible objects in the image. "
                "Return only a JSON array. Each item must be "
                '{"label":"object_name","bbox_2d":[x1,y1,x2,y2]}. '
                f"Coordinates must use the original image pixel space with width={image.width} and height={image.height}. "
                f"Use only standard COCO category names from this closed set: {COCO_CATEGORY_PROMPT_TEXT}. "
                "Do not output attributes, colors, parts, or fine-grained variants. "
                "Keep at most 12 objects."
            )
        if self.od_prompt_mode == "tight_v1":
            return (
                "Detect the most salient visible objects in the image. "
                "Return only minified JSON array items of the form "
                '{"label":"object_name","bbox_2d":[x1,y1,x2,y2]}. '
                f"Use original image pixel coordinates with width={image.width} and height={image.height}. "
                "Each bbox must tightly enclose only the visible extent of that object and exclude surrounding background. "
                "Do not let boxes touch image borders unless the object itself touches the border. "
                "Do not output duplicate labels; if a category appears multiple times, keep only the single most salient instance. "
                "Sort items by visual salience descending. Keep at most 8 objects."
            )
        return (
            "You are doing object detection on a single image. "
            "Return only valid minified JSON array with entries exactly formatted as "
            '{"label":"object_name","bbox_2d":[x1,y1,x2,y2]}. '
            f"Use original image pixel coordinates with width={image.width} and height={image.height}. "
            "Boxes must be tight around the visible object only. Do not include extra context, nearby objects, or large background areas. "
            "Prefer a slightly smaller tight box over a loose oversized box. "
            "Do not duplicate labels; keep only the most salient instance per category. "
            "If an object does not touch the image boundary, its box should not use x=0, y=0, x2=width, or y2=height. "
            "Sort detections by salience descending and keep at most 8 objects."
        )

    @torch.inference_mode()
    def infer_od(self, image: Image.Image, noise, max_new_tokens: int = 128) -> Dict[str, Any]:
        prompt = self._build_od_prompt(image)
        raw = self._generate_text(image=image, noise=noise, prompt_text=prompt, max_new_tokens=max_new_tokens)
        parsed = _extract_json_like(raw)

        labels: List[str] = []
        bboxes: List[List[float]] = []
        items = []
        if isinstance(parsed, list):
            items = parsed
        elif isinstance(parsed, dict):
            for key in ("objects", "detections", "results"):
                if isinstance(parsed.get(key, None), list):
                    items = parsed[key]
                    break
            if not items:
                items = [parsed]

        for item in items:
            out = self._normalize_detection_item(item, image_w=image.width, image_h=image.height)
            if out is None:
                continue
            label, bbox = out
            labels.append(label)
            bboxes.append(bbox)
        return {"labels": labels, "bboxes": bboxes, "raw": raw}

    @torch.inference_mode()
    def infer_region_to_category(self, image: Image.Image, noise, bbox_xywh: List[float], max_new_tokens: int = 64) -> str:
        if self.region_mode == "crop":
            pixel_values, pixel_box, _ = self.image_processor.preprocess_image(
                image=image,
                device=self.device,
                dtype=self.torch_dtype,
                bbox_xywh=bbox_xywh,
            )
            if noise is not None:
                pixel_values = pixel_values + torch.from_numpy(noise).to(self.device, self.torch_dtype)
            adv_image = self._to_pil_from_normalized(pixel_values)
            if pixel_box is None:
                crop = adv_image
            else:
                x1, y1, x2, y2 = [int(round(v)) for v in pixel_box]
                crop = adv_image.crop((x1, y1, x2, y2))
            prompt = "Name the main object in this image using a short noun phrase only."
            return self._generate_text(image=crop, noise=None, prompt_text=prompt, max_new_tokens=max_new_tokens)

        x, y, w, h = [int(round(float(v))) for v in bbox_xywh]
        x1 = x
        y1 = y
        x2 = x + w
        y2 = y + h
        prompt = (
            f"The full image is provided. The image size is width={image.width}, height={image.height}. "
            f"Focus only on the region with bounding box [x, y, w, h] = [{x}, {y}, {w}, {h}] "
            f"(equivalently [x1, y1, x2, y2] = [{x1}, {y1}, {x2}, {y2}]) in original image pixel coordinates. "
            "What is the main object category inside that region? Answer with one short noun phrase only."
        )
        return self._generate_text(image=image, noise=noise, prompt_text=prompt, max_new_tokens=max_new_tokens)

    def _build_open_vocab_prompt(self, image: Image.Image, query_text: str) -> str:
        if self.open_vocab_prompt_mode == "basic":
            return (
                f"Locate the object category '{query_text}' in the image. "
                'Return only JSON: {"bbox_2d":[x1,y1,x2,y2]} if present, or {"bbox_2d": null} if absent. '
                f"Use original image pixel coordinates with width={image.width} and height={image.height}."
            )
        if self.open_vocab_prompt_mode == "tight_v1":
            return (
                f"Locate the single most salient visible instance of category '{query_text}' in the image. "
                'Return only minified JSON: {"bbox_2d":[x1,y1,x2,y2]} if present, or {"bbox_2d": null} if absent. '
                f"Use original image pixel coordinates with width={image.width} and height={image.height}. "
                "The bbox must tightly enclose only the visible extent of that queried object and exclude surrounding context. "
                "Do not let the box touch image borders unless the object itself touches the border. "
                "If multiple instances exist, keep only the single most salient one."
            )
        return (
            f"Find the best localized single instance of object category '{query_text}' in the image. "
            'Return only valid minified JSON: {"bbox_2d":[x1,y1,x2,y2]}. '
            f"Use original image pixel coordinates with width={image.width} and height={image.height}. "
            "The box must be tight around the visible object only. Do not include extra background or nearby objects. "
            "Prefer a slightly smaller tight box over an oversized loose box. "
            "Only return a box if it matches the queried category itself; visually similar categories or object parts do not count. "
            "If multiple instances exist, return only the most salient one."
        )

    @torch.inference_mode()
    def infer_open_vocab(self, image: Image.Image, noise, query_text: str, max_new_tokens: int = 128):
        prompt = self._build_open_vocab_prompt(image=image, query_text=query_text)
        raw = self._generate_text(image=image, noise=noise, prompt_text=prompt, max_new_tokens=max_new_tokens)
        bbox = _extract_first_bbox(raw, image_w=image.width, image_h=image.height)
        return {"bbox": bbox, "raw": raw}

    @torch.inference_mode()
    def infer_vqa(self, image: Image.Image, noise, question: str, choices: List[str], max_new_tokens: int = 32):
        if len(choices) not in (2, 4):
            raise ValueError(f"Qwen VQA only supports 2 or 4 options, got {len(choices)}")
        prompt, labels = self._build_mc_prompt(question, choices)
        raw = self._generate_text(
            image=image,
            noise=noise,
            prompt_text=prompt,
            max_new_tokens=max_new_tokens,
            num_beams=1,
            length_penalty=0.0,
        )
        letter = self._extract_choice_letter(raw, labels)
        if letter is None:
            letter = self._fallback_match_choice(raw, choices, labels)
        return {"choice": letter or "", "raw": raw}
