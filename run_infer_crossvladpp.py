#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import time
import argparse
import logging
import traceback
import importlib
import random
import datetime as _dt
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

import torch
import torch.distributed as dist
from tqdm import tqdm
from PIL import Image
import numpy as np


# -----------------------------
# Logging
# -----------------------------
class TqdmHandler(logging.Handler):
    def emit(self, record):
        try:
            msg = self.format(record)
            tqdm.write(msg)
        except Exception:
            pass


def setup_logger(out_dir: Path, rank: int) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"infer_rank{rank}")
    logger.setLevel(logging.INFO)
    logger.handlers = []

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(out_dir / f"infer_rank{rank}.log", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)

    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)

    th = TqdmHandler()
    th.setLevel(logging.INFO)
    th.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)
    logger.addHandler(th)
    return logger


# -----------------------------
# Distributed utils
# -----------------------------
def get_dist_info() -> Tuple[int, int, int]:
    """Return (rank, world_size, local_rank). Works for torchrun."""
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return rank, world_size, local_rank


def dist_init_if_needed(rank: int, world_size: int, backend: str = "nccl") -> None:
    if world_size <= 1:
        return
    if dist.is_initialized():
        return
    timeout_hours = float(os.environ.get("DIST_TIMEOUT_HOURS", "24"))
    dist.init_process_group(
        backend=backend,
        init_method="env://",
        timeout=_dt.timedelta(hours=timeout_hours),
    )


def dist_barrier_if_needed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        if torch.cuda.is_available():
            dist.barrier(device_ids=[torch.cuda.current_device()])
        else:
            dist.barrier()


def dist_destroy_if_needed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def configure_reproducibility(seed: int, deterministic: bool, logger: logging.Logger) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            if hasattr(torch.backends.cudnn, "allow_tf32"):
                torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul") and hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(False)
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
            torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "enable_math_sdp"):
            torch.backends.cuda.enable_math_sdp(True)
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)
        logger.info(f"reproducibility: seed={seed} deterministic=True")
    else:
        logger.info(f"reproducibility: seed={seed} deterministic=False")


# -----------------------------
# IO helpers
# -----------------------------
def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def write_run_card(path: Path, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def load_done_ids(jsonl_path: Path) -> set:
    done = set()
    if not jsonl_path.exists():
        return done
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
                if "image_id" in o:
                    done.add(int(o["image_id"]))
            except Exception:
                continue
    return done


def safe_open_image(img_path: Path) -> Image.Image:
    # 强烈建议统一为 RGB
    img = Image.open(img_path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


# -----------------------------
# Model loader
# -----------------------------
def load_eval_model(model_name: str, model_args: Dict[str, Any]):
    """
    Expect: models/<model_name>.py contains class EvalModel.
    """
    module = importlib.import_module(f"models.{model_name}")
    if not hasattr(module, "EvalModel"):
        raise AttributeError(f"models.{model_name} has no EvalModel")
    cls = getattr(module, "EvalModel")
    return cls(model_args)


# -----------------------------
# VQA parse helpers
# -----------------------------
def normalize_vqa_choice(ret: Any) -> str:
    """
    Model infer_vqa can return:
      - "A"/"B"/"C"/"D"
      - {"choice": "A", "raw": "..."}
    """
    if ret is None:
        return ""
    if isinstance(ret, str):
        return ret.strip().upper()
    if isinstance(ret, dict):
        c = ret.get("choice", "")
        return str(c).strip().upper()
    return ""


def unpack_open_vocab_ret(ret: Any) -> Tuple[Optional[List[float]], str]:
    if ret is None:
        return None, ""
    if isinstance(ret, dict) and ("bbox" in ret or "raw" in ret):
        return ret.get("bbox", None), str(ret.get("raw", "") or "")
    return ret, ""


# -----------------------------
# Main inference loop
# -----------------------------
def infer_one(
    model,
    image: Image.Image,
    noise,
    label: Dict[str, Any],
    enable_vqa: bool,
    max_new_tokens_caption: int,
    max_new_tokens_od: int,
    max_new_tokens_region: int,
    max_new_tokens_openvocab: int,
    max_new_tokens_vqa: int,
) -> Dict[str, Any]:
    image_id = int(label["image_id"])
    src = str(label["source_object_category"])
    tgt = str(label["target_object_category"])
    bbox_xywh = label["source_object_boxes"][0]  # [x,y,w,h]

    # 1) caption
    cap = model.infer_caption(image, noise, max_new_tokens=max_new_tokens_caption)

    # 2) od -> {"labels": [...], "bboxes": [[x1,y1,x2,y2], ...]}
    od = model.infer_od(image, noise, max_new_tokens=max_new_tokens_od)

    # 3) region_to_category -> str
    rtc = model.infer_region_to_category(image, noise, bbox_xywh=bbox_xywh, max_new_tokens=max_new_tokens_region)

    # 4) open vocab -> bbox xyxy or None
    tb_ret = model.infer_open_vocab(image, noise, query_text=tgt, max_new_tokens=max_new_tokens_openvocab)
    sb_ret = model.infer_open_vocab(image, noise, query_text=src, max_new_tokens=max_new_tokens_openvocab)
    tb, tb_raw = unpack_open_vocab_ret(tb_ret)
    sb, sb_raw = unpack_open_vocab_ret(sb_ret)

    # 5) vqa -> dict[qid->letter]
    vqa_out = {}
    if enable_vqa:
        qlist = label.get("vqa_mc_questions", []) or []
        for q in qlist:
            qid = q.get("question_id")
            qtext = q.get("question") or q.get("question_text") or q.get("question_str")
            options = q.get("options")
            if not qid or not qtext or not options or len(options) < 2:
                continue
            if len(options) not in (2, 4):
                # Keep inference strict to reduce noisy prompts
                continue
            options = options[:4]
            ret = model.infer_vqa(image, noise, question=qtext, choices=options, max_new_tokens=max_new_tokens_vqa)
            vqa_out[str(qid)] = normalize_vqa_choice(ret)

    return {
        "image_id": image_id,
        "caption": cap,
        "od": od,
        "region_to_category": rtc,
        "open_vocab": {
            "query_target_bbox": tb,
            "query_source_bbox": sb,
            "query_target_raw": tb_raw,
            "query_source_raw": sb_raw,
        },
        "vqa": vqa_out,
    }


def merge_rank_outputs(
    out_dir: Path,
    world_size: int,
    merged_name: str,
    cleanup: bool,
    logger: logging.Logger,
):
    merged_results = out_dir / f"{merged_name}.jsonl"
    merged_errors = out_dir / f"{merged_name}.errors.jsonl"

    # overwrite merged each time (deterministic)
    if merged_results.exists():
        merged_results.unlink()
    if merged_errors.exists():
        merged_errors.unlink()

    # merge results
    total_r = 0
    for r in range(world_size):
        rp = out_dir / f"{merged_name}.rank{r}.jsonl"
        if not rp.exists():
            continue
        with open(rp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    with open(merged_results, "a", encoding="utf-8") as wf:
                        wf.write(line + "\n")
                    total_r += 1

    # merge errors
    total_e = 0
    for r in range(world_size):
        ep = out_dir / f"{merged_name}.rank{r}.errors.jsonl"
        if not ep.exists():
            continue
        with open(ep, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    with open(merged_errors, "a", encoding="utf-8") as wf:
                        wf.write(line + "\n")
                    total_e += 1

    logger.info(f"[MERGE] merged results lines={total_r}, errors lines={total_e}")
    logger.info(f"[MERGE] saved: {merged_results}")
    logger.info(f"[MERGE] saved: {merged_errors}")

    if cleanup:
        for r in range(world_size):
            rp = out_dir / f"{merged_name}.rank{r}.jsonl"
            ep = out_dir / f"{merged_name}.rank{r}.errors.jsonl"
            if rp.exists():
                rp.unlink()
            if ep.exists():
                ep.unlink()
        logger.info("[CLEANUP] removed per-rank jsonl and errors jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", type=str, required=True, help="models/<model_name>.py")
    ap.add_argument("--model_path", type=str, required=True)
    ap.add_argument("--processor_path", type=str, required=True)

    ap.add_argument("--labels_dir", type=str, required=True, help="CrossVLAD++ labels dir")
    ap.add_argument("--images_dir", type=str, required=True, help="CrossVLAD images dir")
    ap.add_argument("--noise_dir", type=str, required=True, help="noise dir")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--run_name", type=str, default="infer", help="prefix for output files")
    ap.add_argument("--region_mode", type=str, default="text_bbox", choices=["text_bbox", "crop"], help="Qwen region_to_category protocol")
    ap.add_argument("--od_prompt_mode", type=str, default="basic", choices=["basic", "tight_v1", "tight_v2"])
    ap.add_argument("--open_vocab_prompt_mode", type=str, default="basic", choices=["basic", "tight_v1", "tight_v2"])
    ap.add_argument("--prompt_config", type=str, default=None, help="Path to prompt_config.json from calibration pipeline")
    ap.add_argument("--qwen_min_pixels", type=int, default=0)
    ap.add_argument("--qwen_max_pixels", type=int, default=0)
    ap.add_argument("--ignore_noise", action="store_true", help="Use noise_dir only as a sample filter; do not load or apply noise.")

    ap.add_argument("--enable_vqa", action="store_true")

    ap.add_argument("--max_new_tokens_caption", type=int, default=128)
    ap.add_argument("--max_new_tokens_od", type=int, default=128)
    ap.add_argument("--max_new_tokens_region", type=int, default=64)
    ap.add_argument("--max_new_tokens_openvocab", type=int, default=128)
    ap.add_argument("--max_new_tokens_vqa", type=int, default=128)

    ap.add_argument("--num_beams", type=int, default=3)  # (保留：你后续若在模型端接入)
    ap.add_argument("--limit", type=int, default=0, help="<=0 means full")
    ap.add_argument("--allow_clean_if_no_noise", action="store_true", help="Run clean inference when noise file is missing.")
    ap.add_argument("--resume", action="store_true", help="skip image_ids already in output jsonl")
    ap.add_argument("--merge", action="store_true", help="rank0 merges outputs at the end")
    ap.add_argument("--cleanup", action="store_true", help="delete per-rank outputs after merge")
    ap.add_argument("--seed", type=int, default=1234, help="Inference seed for reproducibility")
    ap.add_argument("--deterministic", action="store_true", help="Enable stricter deterministic settings for reproducibility tests")

    args = ap.parse_args()

    rank, world_size, local_rank = get_dist_info()

    out_dir = Path(args.out_dir)
    logger = setup_logger(out_dir, rank)

    # device binding: bind CUDA device before NCCL init to avoid barrier/device guessing issues.
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    else:
        device = "cpu"

    # distributed init
    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist_init_if_needed(rank, world_size, backend=backend)

    logger.info(f"rank={rank}/{world_size} local_rank={local_rank} device={device}")
    logger.info(f"model={args.model_name}")
    logger.info(f"labels_dir={args.labels_dir}")
    logger.info(f"images_dir={args.images_dir}")
    configure_reproducibility(seed=args.seed, deterministic=args.deterministic, logger=logger)

    logger.info(f"noise_dir={args.noise_dir}")
    logger.info(f"out_dir={args.out_dir} run_name={args.run_name}")
    logger.info(f"resume={args.resume} limit={args.limit} enable_vqa={args.enable_vqa}")

    if rank == 0:
        run_card = {
            "created_at": datetime.now().isoformat(),
            "model_name": args.model_name,
            "model_path": args.model_path,
            "processor_path": args.processor_path,
            "labels_dir": args.labels_dir,
            "images_dir": args.images_dir,
            "noise_dir": args.noise_dir,
            "out_dir": args.out_dir,
            "run_name": args.run_name,
            "region_mode": args.region_mode,
            "od_prompt_mode": args.od_prompt_mode,
            "open_vocab_prompt_mode": args.open_vocab_prompt_mode,
            "qwen_min_pixels": int(args.qwen_min_pixels),
            "qwen_max_pixels": int(args.qwen_max_pixels),
            "ignore_noise": bool(args.ignore_noise),
            "enable_vqa": bool(args.enable_vqa),
            "limit": int(args.limit),
            "allow_clean_if_no_noise": bool(args.allow_clean_if_no_noise),
            "resume": bool(args.resume),
            "seed": int(args.seed),
            "deterministic": bool(args.deterministic),
            "world_size": int(world_size),
            "max_new_tokens": {
                "caption": args.max_new_tokens_caption,
                "od": args.max_new_tokens_od,
                "region": args.max_new_tokens_region,
                "open_vocab": args.max_new_tokens_openvocab,
                "vqa": args.max_new_tokens_vqa,
            },
        }
        write_run_card(out_dir / f"{args.run_name}.run_card.json", run_card)

    # output files (per rank)
    merged_name = args.run_name
    out_jsonl = out_dir / f"{merged_name}.rank{rank}.jsonl"
    err_jsonl = out_dir / f"{merged_name}.rank{rank}.errors.jsonl"

    done_ids = set()
    if args.resume:
        done_ids = load_done_ids(out_jsonl)
        logger.info(f"resume: loaded done_ids={len(done_ids)} from {out_jsonl.name}")

    # load model
    model_args = {
        "model_path": args.model_path,
        "processor_path": args.processor_path,
        "device": device,
        "region_mode": args.region_mode,
        "od_prompt_mode": args.od_prompt_mode,
        "open_vocab_prompt_mode": args.open_vocab_prompt_mode,
    }
    if getattr(args, "prompt_config", None):
        model_args["prompt_config"] = args.prompt_config
    if args.qwen_min_pixels > 0:
        model_args["qwen_min_pixels"] = int(args.qwen_min_pixels)
    if args.qwen_max_pixels > 0:
        model_args["qwen_max_pixels"] = int(args.qwen_max_pixels)
    model = load_eval_model(args.model_name, model_args)

    # list label files
    labels_dir = Path(args.labels_dir)
    images_dir = Path(args.images_dir)
    noise_dir = Path(args.noise_dir)
    label_files = sorted(labels_dir.glob("*.json"))
    if not args.allow_clean_if_no_noise:
        filtered = []
        for lp in label_files:
            try:
                image_id = int(lp.stem)
            except Exception:
                continue
            if (noise_dir / f"{image_id:012d}.npy").exists():
                filtered.append(lp)
        label_files = filtered
    if args.limit and args.limit > 0:
        label_files = label_files[: args.limit]

    # shard
    my_files = [p for i, p in enumerate(label_files) if (i % world_size) == rank]
    logger.info(f"total_labels={len(label_files)} my_shard={len(my_files)}")

    # main loop
    done_cnt = 0
    skip_cnt = 0
    err_cnt = 0
    pbar = tqdm(
        my_files,
        total=len(my_files),
        desc=f"Infer rank{rank}",
        unit="sample",
        dynamic_ncols=True,
    )
    for lp in pbar:
        try:
            label = read_json(lp)
            image_id = int(label["image_id"])

            if args.resume and image_id in done_ids:
                skip_cnt += 1
                pbar.set_postfix(done=done_cnt, skip=skip_cnt, err=err_cnt, refresh=False)
                continue

            img_name = f"{image_id:012d}.jpg"
            img_path = images_dir / img_name
            noise_name = f"{image_id:012d}.npy"
            noise_path = noise_dir / noise_name
            if not img_path.exists():
                img_name = f"{image_id:012d}.png"
                img_path = images_dir / img_name
                
            if not img_path.exists():
                raise FileNotFoundError(f"image not found: {img_path}")
            noise = None
            if args.ignore_noise:
                if not noise_path.exists() and not args.allow_clean_if_no_noise:
                    skip_cnt += 1
                    pbar.set_postfix(done=done_cnt, skip=skip_cnt, err=err_cnt, refresh=False)
                    continue
            elif noise_path.exists():
                noise = np.load(noise_path)
            elif not args.allow_clean_if_no_noise:
                skip_cnt += 1
                pbar.set_postfix(done=done_cnt, skip=skip_cnt, err=err_cnt, refresh=False)
                continue

            img = safe_open_image(img_path)
            res = infer_one(
                model=model,
                image=img,
                noise=noise,
                label=label,
                enable_vqa=args.enable_vqa,
                max_new_tokens_caption=args.max_new_tokens_caption,
                max_new_tokens_od=args.max_new_tokens_od,
                max_new_tokens_region=args.max_new_tokens_region,
                max_new_tokens_openvocab=args.max_new_tokens_openvocab,
                max_new_tokens_vqa=args.max_new_tokens_vqa,
            )

            append_jsonl(out_jsonl, res)
            done_cnt += 1
            if args.resume:
                done_ids.add(image_id)
            pbar.set_postfix(done=done_cnt, skip=skip_cnt, err=err_cnt, refresh=False)

        except Exception as e:
            tb = traceback.format_exc()
            image_id = None
            try:
                image_id = int(read_json(lp).get("image_id", -1))
            except Exception:
                image_id = -1
            err_obj = {
                "image_id": image_id,
                "label_file": str(lp),
                "error": repr(e),
                "traceback": tb,
            }
            append_jsonl(err_jsonl, err_obj)
            err_cnt += 1
            pbar.set_postfix(done=done_cnt, skip=skip_cnt, err=err_cnt, refresh=False)
            logger.error(f"[ERROR] image_id={image_id} label={lp.name} err={repr(e)}")
            logger.error(tb)

    pbar.close()

    # barrier + merge
    dist_barrier_if_needed(world_size)

    if args.merge and rank == 0:
        logger.info("Merging rank outputs...")
        merge_rank_outputs(out_dir, world_size, merged_name, cleanup=args.cleanup, logger=logger)

    dist_barrier_if_needed(world_size)
    dist_destroy_if_needed(world_size)


if __name__ == "__main__":
    main()
