from __future__ import annotations

import hashlib
import json
import math
import time
from os import PathLike
from pathlib import Path
from typing import Optional, Any, Literal

import torch
from diffusers import QwenImageEditPlusPipeline
from diffusers.models import QwenImageTransformer2DModel
from dotenv import load_dotenv
from PIL import Image
from pydantic import BaseModel, Field
from safetensors import safe_open

from config import Settings
from logger_config import logger
from modules.image_edit.qwen_manager import QwenManager
from schemas.custom_types import BFloatTensor, IntTensor

load_dotenv()

class EmbeddedPrompting(BaseModel):
    prompt_embeds: BFloatTensor
    prompt_embeds_mask: Optional[IntTensor] = None

class TextPrompting(BaseModel):
    prompt: str = Field(alias="positive")
    negative_prompt: Optional[str] = Field(default=None, alias="negative")

class QwenEditModule(QwenManager):
    """Qwen module for image editing operations."""

    def __init__(self, settings: Settings, upscaler=None):
        super().__init__(settings)
        self._empty_image = Image.new('RGB', (1024, 1024))

        self.base_model_path = settings.qwen_edit_base_model_path
        self.edit_model_path = settings.qwen_edit_model_path
        self.prompt_path = settings.qwen_edit_prompt_path
        self.prompting = self._set_prompting()
        self.upscaler = upscaler  # Optional upscaler for edited view
        
        # For edited view, use lower resolution (256x256) for faster generation
        # Then upscale to 1024x1024 using Real-ESRGAN
        self.edited_view_height = getattr(settings, 'qwen_edited_view_height', 256)
        self.edited_view_width = getattr(settings, 'qwen_edited_view_width', 256)

        self.pipe_config = {
            "num_inference_steps": settings.num_inference_steps,
            "true_cfg_scale": settings.true_cfg_scale,
            "height": settings.qwen_edit_height,
            "width": settings.qwen_edit_width,

        }
        
        # Separate config for edited view (lower resolution)
        self.edited_view_pipe_config = {
            "num_inference_steps": settings.num_inference_steps,
            "true_cfg_scale": settings.true_cfg_scale,
            "height": self.edited_view_height,
            "width": self.edited_view_width,
        }

    def _set_text_prompting(self, path: Optional[PathLike] = None) -> TextPrompting:
        path = path or self.prompt_path
        with open(path, "r") as f:
            edit_prompt = TextPrompting.model_validate_json(json.dumps(json.load(f)))
            return edit_prompt


    def _set_embedded_prompting(self, path: Optional[PathLike] = None) -> EmbeddedPrompting:
        path = path or self.prompt_path
        with safe_open(path, framework="pt", device=self.device) as f:
            tensors = {key: f.get_tensor(key) for key in f.keys()}
            embedding = EmbeddedPrompting(**tensors)
        return embedding
    
    def _set_prompting(self, path: Optional[PathLike] = None) -> TextPrompting | EmbeddedPrompting:
        path = Path(path or self.prompt_path)
        if path.suffix == ".safetensors":
            return self._set_embedded_prompting(path)
        else:
            return self._set_text_prompting(path)

    def _get_model_transformer(self):
        """Load the Nunchaku Qwen transformer for image editing."""
        return QwenImageTransformer2DModel.from_pretrained(
            self.edit_model_path,
            subfolder="transformer",
            torch_dtype=self.dtype
        )

    def _get_model_pipe(self, transformer, scheduler):

        return QwenImageEditPlusPipeline.from_pretrained(
                self.edit_model_path,
                transformer=transformer,
                scheduler=scheduler,
                torch_dtype=self.dtype
            )

    def _get_scheduler_config(self):
        """Return scheduler configuration for image editing."""
        return {
            "base_image_seq_len": 256,
            "base_shift": math.log(3),  # We use shift=3 in distillation
            "invert_sigmas": False,
            "max_image_seq_len": 8192,
            "max_shift": math.log(3),  # We use shift=3 in distillation
            "num_train_timesteps": 1000,
            "shift": 1.0,
            "shift_terminal": None,  # set shift_terminal to None
            "stochastic_sampling": False,
            "time_shift_type": "exponential",
            "use_beta_sigmas": False,
            "use_dynamic_shifting": True,
            "use_exponential_sigmas": False,
            "use_karras_sigmas": False,
        }

    def _prepare_input_image(self, image: Image.Image, megapixels: float = 1.0):
        total = int(megapixels * 1024 * 1024)

        scale_by = math.sqrt(total / (image.width * image.height))
        width = round(image.width * scale_by)
        height = round(image.height * scale_by)

        return image.resize((width, height), Image.Resampling.LANCZOS)

    def _run_model_pipe(self, seed: Optional[int] = None, pipe_config_override: Optional[dict] = None, **kwargs):
        if seed:
            kwargs.update(dict(generator=torch.Generator(device=self.device).manual_seed(seed)))
        image = kwargs.pop("image", self._empty_image)
        config = pipe_config_override if pipe_config_override is not None else self.pipe_config
        result = self.pipe(
                image=image,
                **config,
                **kwargs)
        return result
    
    def _run_edit_pipe(self,
                       prompt_image: Image.Image,
                       seed: Optional[int] = None,
                       use_edited_view_config: bool = False,
                       **kwargs):
        prompt_image = self._prepare_input_image(prompt_image)
        logger.info(f"Prompt image size: {prompt_image.size}")
        logger.info(f"Prompt image: {kwargs}")
        pipe_config = self.edited_view_pipe_config if use_edited_view_config else self.pipe_config
        return self._run_model_pipe(seed=seed, image=prompt_image, pipe_config_override=pipe_config, **kwargs)
    
    
    def edit_image(self, prompt_image: Image.Image, seed: int, prompt: Optional[str] = None):
        """
        Edit the image using Qwen Edit.
        Generates at 256x256 for faster processing, then upscales to 1024x1024 using Real-ESRGAN.

        Args:
            prompt_image: The prompt image to edit.
            seed: Random seed for generation
            prompt: Optional prompt override

        Returns:
            The edited image (upscaled to 1024x1024).
        """
        if self.pipe is None:
            logger.error("Edit Model is not loaded")
            raise RuntimeError("Edit Model is not loaded")
        
        try:
            start_time = time.time()

            prompting = self.prompting.model_dump()
            if prompt:
                prompting["prompt"] = prompt
            
            # Generate at 256x256 for faster processing
            logger.info(f"Generating edited view at {self.edited_view_height}x{self.edited_view_width}...")
            result = self._run_edit_pipe(
                prompt_image=prompt_image,
                use_edited_view_config=True,  # Use 256x256 config
                **prompting,
                seed=seed
            )
            
            low_res_image = result.images[0]
            logger.info(f"Generated edited view at {low_res_image.size[0]}x{low_res_image.size[1]}")
            
            # Upscale to 1024x1024 using Real-ESRGAN if available
            if self.upscaler and self.upscaler.is_ready():
                logger.info(f"Upscaling edited view from {low_res_image.size[0]}x{low_res_image.size[1]} to 1024x1024...")
                image_edited = self.upscaler.upscale_image(low_res_image)
                logger.info(f"Upscaled edited view to {image_edited.size[0]}x{image_edited.size[1]}")
            else:
                # Fallback: resize using LANCZOS if upscaler not available
                logger.warning(f"Upscaler not available, resizing edited view using LANCZOS")
                image_edited = low_res_image.resize((1024, 1024), Image.Resampling.LANCZOS)
            
            generation_time = time.time() - start_time
            logger.success(f"Edited image generated in {generation_time:.2f}s, Size: {image_edited.size}, Seed: {seed}")
            
            return image_edited
            
        except Exception as e:
            logger.error(f"Error generating image: {e}")
            raise e