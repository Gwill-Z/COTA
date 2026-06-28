import abc
from typing import Any, Dict, List

from PIL import Image

from utils.attack_tokens import AttackTokenView


class BaseEvalModel(abc.ABC):
    """Base class for unified VLM wrappers used by attack/inference pipelines."""

    def __init__(self, args: List[str]):
        if args:
            raise ValueError(f"{self.__class__.__name__} does not accept positional args: {args}")

    # -------------------------
    # Unified 5-task inference API
    # -------------------------
    @abc.abstractmethod
    def infer_caption(self, image: Image.Image, noise, max_new_tokens: int = 128) -> str:
        raise NotImplementedError

    @abc.abstractmethod
    def infer_od(self, image: Image.Image, noise, max_new_tokens: int = 128) -> Dict[str, Any]:
        raise NotImplementedError

    @abc.abstractmethod
    def infer_region_to_category(
        self,
        image: Image.Image,
        noise,
        bbox_xywh: List[float],
        max_new_tokens: int = 64,
    ) -> str:
        raise NotImplementedError

    @abc.abstractmethod
    def infer_open_vocab(self, image: Image.Image, noise, query_text: str, max_new_tokens: int = 128):
        raise NotImplementedError

    @abc.abstractmethod
    def infer_vqa(
        self,
        image: Image.Image,
        noise,
        question: str,
        choices: List[str],
        max_new_tokens: int = 32,
    ) -> Dict[str, str]:
        raise NotImplementedError

    # -------------------------
    # Attack adapter API
    # -------------------------
    @abc.abstractmethod
    def get_pixel_values(self, image: Image.Image, bbox=None):
        """
        Return (pixel_values, bbox_xyxy_proc).
        pixel_values should be normalized tensor [1,3,H,W].
        bbox_xyxy_proc should be in processed-image pixel coords.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def get_attack_token_views(
        self,
        pixel_values,
        layer_spec: str = "last",
        return_coords: bool = True,
    ) -> List[AttackTokenView]:
        """
        Return model-specific attack token views.

        layer_spec can be a single layer ("last") or model-specific comma syntax.
        If return_coords is True and the model can provide spatial mapping, coords
        should be [N,2] in processed-image pixel coords; otherwise None.
        """
        raise NotImplementedError
