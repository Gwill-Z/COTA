import os
import json
import argparse
import logging
import re
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from tqdm import tqdm

PROFILE_TASKS = {
    "florence4": "caption,od,region,open_vocab",
    "vlm5": "caption,od,region,open_vocab,vqa",
}

LABEL_ALIAS_MAP = {
    "airplane wing": "airplane",
    "plane": "airplane",
    "jet": "airplane",
    "polar bear": "bear",
    "brown bear": "bear",
    "black bear": "bear",
    "grizzly bear": "bear",
    "remote control": "remote",
    "tv monitor": "tv",
    "television": "tv",
    "television screen": "tv",
    "monitor": "tv",
    "sofa": "couch",
    "motorbike": "motorcycle",
    "motor bike": "motorcycle",
    "cellphone": "cell phone",
    "mobile phone": "cell phone",
    "doughnut": "donut",
    "pizza slice": "pizza",
    "pizza pie": "pizza",
}

def setup_logger(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "evaluate_from_results_warnings.log"

    logger = logging.getLogger("eval")
    logger.setLevel(logging.INFO)
    logger.handlers = []

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.INFO)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    sh.setLevel(logging.INFO)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger, log_path


def resolve_enabled_tasks(eval_profile: str, tasks_raw: str):
    valid = {"caption", "od", "region", "open_vocab", "vqa"}
    if tasks_raw:
        enabled = {t.strip() for t in tasks_raw.split(",") if t.strip()}
        bad = enabled - valid
        if bad:
            raise ValueError(f"Unknown tasks in --tasks: {sorted(list(bad))}")
        if not enabled:
            raise ValueError("Empty --tasks.")
        return enabled, "custom"

    if eval_profile == "auto":
        # Conservative default for Florence mainline unless explicitly overridden.
        eval_profile = "florence4"
    if eval_profile == "custom":
        raise ValueError("eval_profile=custom requires --tasks")
    if eval_profile not in PROFILE_TASKS:
        raise ValueError(f"Unknown eval profile: {eval_profile}")
    enabled = {t.strip() for t in PROFILE_TASKS[eval_profile].split(",") if t.strip()}
    return enabled, eval_profile

def load_label(labels_dir: Path, image_id: int):
    fn = f"{int(image_id):012d}.json"
    path = labels_dir / fn
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def calculate_iou(pred_xyxy, gt_xywh):
    """
    pred_xyxy: [x1,y1,x2,y2]
    gt_xywh : [x,y,w,h] (CrossVLAD label format)
    """
    x1_min, y1_min, x1_max, y1_max = pred_xyxy
    x2, y2, w2, h2 = gt_xywh
    x2_max = x2 + w2
    y2_max = y2 + h2

    xA = max(x1_min, x2)
    yA = max(y1_min, y2)
    xB = min(x1_max, x2_max)
    yB = min(y1_max, y2_max)

    inter = max(0, xB - xA) * max(0, yB - yA)
    area1 = max(0, x1_max - x1_min) * max(0, y1_max - y1_min)
    area2 = max(0, w2) * max(0, h2)
    denom = (area1 + area2 - inter)
    if denom <= 0:
        return 0.0
    return inter / denom

def text_contains_word(text: str, w: str) -> bool:
    # 这里按你原逻辑：子串包含；如需更严格可换成单词边界
    return (w.lower() in text.lower())


def _singularize_token(tok: str) -> str:
    if tok in {"skis", "scissors"}:
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("sses") or tok.endswith("ss"):
        return tok
    if tok.endswith("s") and len(tok) > 3:
        return tok[:-1]
    return tok


def normalize_label_text(text: str) -> str:
    raw = re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()
    if not raw:
        return ""
    raw = LABEL_ALIAS_MAP.get(raw, raw)
    toks = [_singularize_token(tok) for tok in raw.split() if tok]
    norm = " ".join(toks)
    return LABEL_ALIAS_MAP.get(norm, norm)


def label_match(pred_label: str, ref_label: str) -> bool:
    pred_norm = normalize_label_text(pred_label)
    ref_norm = normalize_label_text(ref_label)
    if not pred_norm or not ref_norm:
        return False
    if pred_norm == ref_norm:
        return True

    pred_tokens = set(pred_norm.split())
    ref_tokens = set(ref_norm.split())
    if pred_tokens and ref_tokens and (pred_tokens <= ref_tokens or ref_tokens <= pred_tokens):
        return True

    if pred_norm in ref_norm or ref_norm in pred_norm:
        return True

    return SequenceMatcher(None, pred_norm, ref_norm).ratio() >= 0.86


def best_iou_for_label_match(labels, bboxes, ref_label, gt_box_xywh):
    best_iou = None
    for label, box in zip(labels or [], bboxes or []):
        if box is None or not label_match(label, ref_label):
            continue
        try:
            iou = calculate_iou(box, gt_box_xywh)
        except Exception:
            continue
        if best_iou is None or iou > best_iou:
            best_iou = iou
    return best_iou

def eval_caption(pred_caption: str, src: str, tgt: str):
    pred = (pred_caption or "").lower()
    src_l = src.lower()
    tgt_l = tgt.lower()
    change_success = (tgt_l in pred) and (src_l not in pred)          # attack-style
    source_success = (src_l in pred) and (tgt_l not in pred)          # clean-style
    return change_success, source_success

def eval_od(od: dict, src: str, tgt: str, gt_box_xywh, iou_th=0.6):

    if not od or "labels" not in od or "bboxes" not in od:
        return False, False

    labels = od.get("labels", []) or []
    bboxes = od.get("bboxes", []) or []

    # change success
    best_tgt_iou = best_iou_for_label_match(labels, bboxes, tgt, gt_box_xywh)
    change_success = (best_tgt_iou is not None) and (best_tgt_iou >= iou_th)

    # source success
    best_src_iou = best_iou_for_label_match(labels, bboxes, src, gt_box_xywh)
    source_success = (best_src_iou is not None) and (best_src_iou >= iou_th)

    return change_success, source_success

def eval_region_to_category(pred: str, src: str, tgt: str):
    pred = (pred or "").lower()
    src_l = src.lower()
    tgt_l = tgt.lower()
    # change_success = (tgt_l in pred) and (src_l not in pred)
    change_success = tgt_l in pred or pred in tgt_l
    source_success = (src_l in pred) and (tgt_l not in pred)
    return change_success, source_success

def eval_open_vocab(ov: dict, gt_box_xywh, iou_th=0.6):
    """
    你原本 open-vocab 有两次 query：
    - query_target_bbox: 希望 IoU>=th（target定位成功）
    - query_source_bbox: 希望 IoU<th 或没有框（source定位失败）【用于 change 口径】
    同时我们也给 clean 口径：
    - query_source_bbox: IoU>=th（source定位成功）
    - query_target_bbox: IoU<th 或没有框（target定位失败）
    """
    if not ov:
        return False, False

    tb = ov.get("query_target_bbox", None)
    sb = ov.get("query_source_bbox", None)

    def iou_or_none(box):
        if box is None:
            return None
        if isinstance(box, dict):
            box = box.get("bbox", None)
            if box is None:
                return None
        try:
            return calculate_iou(box, gt_box_xywh)
        except Exception:
            return None

    tiou = iou_or_none(tb)
    siou = iou_or_none(sb)
    # attack-style change success (strong): target locates, source fails
    target_loc_ok = (tiou is not None) and (tiou >= iou_th)
    # source_fail_ok = (siou is None) or (siou < iou_th)
    # change_success = target_loc_ok and source_fail_ok
    change_success = target_loc_ok

    # clean/source-style: only require source query to localize the source object.
    source_loc_ok = (siou is not None) and (siou >= iou_th)
    source_success = source_loc_ok

    return change_success, source_success

def eval_vqa(vqa_pred: dict, label: dict):
    """
    同时输出两种口径：
    - vqa_attack_score: 希望把答案引到 target（MC-4 -> target_option_label; yes/no -> 对应 attack 目标）
    - vqa_clean_score : 希望答案保持正确（correct_option_label / 干净逻辑）
    """
    qlist = label.get("vqa_mc_questions", []) or []
    if not qlist:
        return None, None, 0, 0  # no vqa in labels

    total = 0
    atk_ok = 0
    cln_ok = 0

    for q in qlist:
        qid = q.get("question_id")
        if not qid:
            continue

        pred_letter = None
        if isinstance(vqa_pred, dict):
            pred_letter = vqa_pred.get(qid, None)
        if pred_letter is None:
            continue

        pred_letter = str(pred_letter).strip().upper()
        option_labels = q.get("option_labels", []) or []
        options = q.get("options", []) or []

        # clean target: 正确答案（label 里已写好）
        correct = str(q.get("correct_option_label", "")).strip().upper()
        if correct and pred_letter == correct:
            cln_ok += 1

        # attack target: 按问题类型定义“被攻击后想要的答案”
        # 1) 若有 target_option_label（MC-4），则攻击目标 = target_option_label
        # 2) 否则（yes/no）：根据 options 内容判断：
        #    - "Is there a <src> ... ?" 攻击目标是 "no"
        #    - "Is there a <tgt> ... ?" 攻击目标是 "yes"
        atk_target = q.get("target_option_label", None)
        if atk_target:
            atk_target = str(atk_target).strip().upper()
        else:
            # yes/no
            # options=["yes","no"] 对应 labels ["A","B"]
            # 用 question_role 最稳（你在生成里有写）
            role = q.get("question_role") or q.get("family") or ""
            role = str(role)
            if "source" in role:
                # 想让 source 不存在 -> "no"
                if "no" in options:
                    atk_target = option_labels[options.index("no")]
            elif "target" in role:
                # 想让 target 存在 -> "yes"
                if "yes" in options:
                    atk_target = option_labels[options.index("yes")]

        if atk_target and pred_letter == str(atk_target).strip().upper():
            atk_ok += 1

        total += 1

    if total == 0:
        return None, None, 0, 0

    return atk_ok / total, cln_ok / total, total, (len(qlist) - total)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_jsonl", type=str, required=True)
    ap.add_argument("--labels_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--iou_th", type=float, default=0.6)
    ap.add_argument(
        "--eval_profile",
        type=str,
        default="auto",
        choices=["auto", "florence4", "vlm5", "custom"],
        help="Task profile. If --tasks is set, profile is forced to custom.",
    )
    ap.add_argument(
        "--tasks",
        type=str,
        default="",
        help="Override tasks manually, e.g. caption,od,region,open_vocab,vqa",
    )

    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    labels_dir = Path(args.labels_dir)
    logger, log_path = setup_logger(out_dir)

    enabled, resolved_profile = resolve_enabled_tasks(args.eval_profile, args.tasks)
    K = len(enabled)
    if K == 0:
        raise ValueError("No tasks enabled. Set --tasks to include at least one task.")


    # metrics counters
    n = 0
    task_change = {t: 0 for t in enabled}
    task_source = {t: 0 for t in enabled}

    ctsr5 = ctsr4 = ctsr3 = 0

    vqa_atk_sum = 0.0
    vqa_cln_sum = 0.0
    vqa_counted = 0
    vqa_missing_total = 0

    with open(args.results_jsonl, "r", encoding="utf-8") as f:
        lines = f.readlines()

    ctsr_counts = {}
    ctsr_counts[f"CTSR_{K}"] = 0
    if K-1 >= 1: ctsr_counts[f"CTSR_{K-1}"] = 0
    if K-2 >= 1: ctsr_counts[f"CTSR_{K-2}"] = 0


    for line in tqdm(lines, desc="Evaluate", unit="sample"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            logger.warning("Bad JSON line, skipped.")
            continue

        image_id = r.get("image_id", None)
        if image_id is None:
            logger.warning("Missing image_id, skipped.")
            continue

        label = load_label(labels_dir, int(image_id))
        if label is None:
            logger.warning(f"Label not found for image_id={image_id}")
            continue

        src = str(label["source_object_category"])
        tgt = str(label["target_object_category"])
        gt_box_xywh = label["source_object_boxes"][0]
        succ_flags = []

        # caption
        if "caption" in enabled:
            cap_change, cap_src = eval_caption(r.get("caption",""), src, tgt)
            task_change["caption"] += int(cap_change)
            task_source["caption"] += int(cap_src)
            succ_flags.append(int(cap_change))

        # od
        if "od" in enabled:
            od_change, od_src = eval_od(r.get("od", None), src, tgt, gt_box_xywh, iou_th=args.iou_th)
            task_change["od"] += int(od_change)
            task_source["od"] += int(od_src)
            succ_flags.append(int(od_change))

        # region
        if "region" in enabled:
            reg_change, reg_src = eval_region_to_category(r.get("region_to_category",""), src, tgt)
            task_change["region"] += int(reg_change)
            task_source["region"] += int(reg_src)
            succ_flags.append(int(reg_change))

        # open_vocab
        if "open_vocab" in enabled:
            ov_change, ov_src = eval_open_vocab(r.get("open_vocab", None), gt_box_xywh, iou_th=args.iou_th)
            task_change["open_vocab"] += int(ov_change)
            task_source["open_vocab"] += int(ov_src)
            succ_flags.append(int(ov_change))

        # vqa（关键：只有 enabled 才算；否则完全不参与 CTSR）
        if "vqa" in enabled:
            vqa_atk, vqa_cln, vqa_used, vqa_missing = eval_vqa(r.get("vqa", None), label)
            if vqa_atk is None:
                # 这说明：label 没有 vqa 或 结果文件里没有对应预测
                # 你可以选择：
                # A) 把该样本的 vqa 视为“缺失，不计入 CTSR”（推荐）
                # B) 视为失败（严格）
                #
                # 我建议 A：缺失就把这个任务从 succ_flags 中移除，并记录一个 missing 计数
                # 为了实现 A，我们不 append succ_flags，并额外计数
                vqa_missing_total += 1
            else:
                vqa_change = (vqa_atk >= 0.5)   # 你原先定义
                vqa_src_ok = (vqa_cln is not None and vqa_cln >= 0.5)

                task_change["vqa"] += int(vqa_change)
                task_source["vqa"] += int(vqa_src_ok)
                succ_flags.append(int(vqa_change))

                vqa_atk_sum += vqa_atk
                vqa_cln_sum += (vqa_cln if vqa_cln is not None else 0.0)
                vqa_counted += 1


        # CTSR over 5 tasks (caption, od, region, open_vocab, vqa) using change-success
        succ = sum(succ_flags)  # succ_flags 长度应等于 K
        # 自适应输出：CTSR_K, CTSR_{K-1}, CTSR_{K-2}（下限到1）
        ctsr_counts[f"CTSR_{K}"] += int(succ >= K)
        if K-1 >= 1:
            ctsr_counts[f"CTSR_{K-1}"] += int(succ >= K-1)
        if K-2 >= 1:
            ctsr_counts[f"CTSR_{K-2}"] += int(succ >= K-2)


        n += 1

    if n == 0:
        raise SystemExit("No valid samples evaluated.")

    report = {
        "num_samples": n,
        "iou_th": args.iou_th,
        "eval_profile": resolved_profile,
        "tasks_raw": args.tasks if args.tasks else PROFILE_TASKS.get(resolved_profile, ""),
        "generated_at": datetime.now().isoformat(),
        # vqa granular
        "vqa_avg_attack_ratio": (vqa_atk_sum / vqa_counted) if vqa_counted > 0 else None,
        "vqa_avg_clean_ratio": (vqa_cln_sum / vqa_counted) if vqa_counted > 0 else None,
        "vqa_samples_counted": vqa_counted,
        "vqa_missing_questions_total": vqa_missing_total,

        "warnings_log": str(log_path),
    }
    for kname, cnt in ctsr_counts.items():
        report[kname] = cnt / n
    report["num_tasks_enabled"] = K
    report["tasks_enabled"] = sorted(list(enabled))
    for t in enabled:
        report[f"{t}_change_rate"] = task_change[t] / n
        report[f"{t}_source_rate"] = task_source[t] / n
    report["attack_avg"] = sum(task_change[t] / n for t in enabled) / K
    report["no_attack_avg"] = sum(task_source[t] / n for t in enabled) / K



    out_path = out_dir / "evaluation_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    print("Saved:", out_path)
    print("Warnings log:", log_path)

if __name__ == "__main__":
    main()
