import os
import json
import random
from typing import Dict, List, Optional, Union
import numpy as np
import torch
from PIL import Image
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

def _default_florence_path():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(project_root, "Florence-2-large")

def load_florence2_model(device, module, model_path: Optional[str] = None, processor_path: Optional[str] = None):
    path = model_path or _default_florence_path()
    proc_path = processor_path or path
    model_args = {
        "model_path": path,
        "processor_path": proc_path,
        "device": device,
    }
    return module.EvalModel(model_args)

def load_generic_model(device, module, model_path: Optional[str] = None, processor_path: Optional[str] = None, extra_model_args: Optional[Dict] = None):
    model_args = {
        "model_path": model_path,
        "processor_path": processor_path or model_path,
        "device": device,
    }
    if extra_model_args:
        model_args.update(extra_model_args)
    return module.EvalModel(model_args)

def load_model(
    device,
    module,
    model_name,
    model_path: Optional[str] = None,
    processor_path: Optional[str] = None,
    extra_model_args: Optional[Dict] = None,
):
    if model_name == "florence2":
        return load_florence2_model(
            device=device,
            module=module,
            model_path=model_path,
            processor_path=processor_path,
        )
    if model_name in {"qwen2_5_vl", "qwen3_vl", "internvl2_5", "internvl3_5"}:
        return load_generic_model(
            device=device,
            module=module,
            model_path=model_path,
            processor_path=processor_path,
            extra_model_args=extra_model_args,
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")
