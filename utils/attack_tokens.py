from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch


@dataclass
class AttackTokenView:
    """
    Unified attack token container used by model-specific adapters.

    Attributes:
      layer_name: Human-readable layer identifier (e.g., "last", "vision_mid_12").
      tokens: Tensor of shape [B, N, D], expected B=1 during attack.
      coords: Optional tensor of shape [N, 2] in processed-image pixel coords.
      provenance: Optional metadata for compressed/merged tokens.
    """

    layer_name: str
    tokens: torch.Tensor
    coords: Optional[torch.Tensor] = None
    provenance: Optional[Dict[str, Any]] = None

