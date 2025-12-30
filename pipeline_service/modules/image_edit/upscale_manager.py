"""
Real-ESRGAN Upscaling Manager
Handles image upscaling using Real-ESRGAN for 4x upscaling (256x256 -> 1024x1024)
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

import torch
from PIL import Image

from config import Settings
from logger_config import logger


class UpscaleManager:
    """Manager for Real-ESRGAN image upscaling"""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = None
        self.device = f"cuda:{settings.qwen_gpu}" if torch.cuda.is_available() else "cpu"
        self.is_loaded = False
        
        # Get weights path
        libs_path = Path(__file__).parent.parent.parent / "libs" / "realesrgan"
        self.weights_path = libs_path / "weights" / "RealESRGAN_x4.pth"
        
    async def startup(self) -> None:
        """Initialize Real-ESRGAN model"""
        logger.info("Initializing Real-ESRGAN upscaler...")
        
        try:
            # Check if Real-ESRGAN is available
            try:
                import sys
                libs_path = Path(__file__).parent.parent.parent / "libs"
                if str(libs_path) not in sys.path:
                    sys.path.insert(0, str(libs_path))
                
                # Import RealESRGAN from the copied module
                from realesrgan import RealESRGAN
                realesrgan_available = True
            except ImportError as e:
                logger.error(f"Real-ESRGAN not available: {e}")
                logger.warning("Upscaling will be disabled")
                realesrgan_available = False
                self.is_loaded = False
                return
            
            if realesrgan_available:
                # Initialize Real-ESRGAN
                device = torch.device(self.device)
                self.model = RealESRGAN(device, scale=4)
                
                # Load weights with download fallback
                try:
                    self.model.load_weights(str(self.weights_path), download=True)
                    self.is_loaded = True
                    logger.success("Real-ESRGAN upscaler ready (4x scale)")
                except Exception as e:
                    logger.error(f"Failed to load Real-ESRGAN weights: {e}")
                    logger.warning("Upscaling will be disabled")
                    self.is_loaded = False
                    self.model = None
        except Exception as e:
            logger.error(f"Failed to initialize Real-ESRGAN: {e}")
            self.is_loaded = False
            self.model = None
    
    async def shutdown(self) -> None:
        """Shutdown upscaler and free resources"""
        if self.model is not None:
            del self.model
            self.model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        self.is_loaded = False
        logger.info("Real-ESRGAN upscaler closed")
    
    def is_ready(self) -> bool:
        """Check if upscaler is ready"""
        return self.is_loaded and self.model is not None
    
    def upscale_image(self, image: Image.Image, batch_size: Optional[int] = None, patch_size: Optional[int] = None) -> Optional[Image.Image]:
        """
        Upscale an image using Real-ESRGAN (4x upscaling)
        
        Args:
            image: Input PIL Image (typically 256x256)
            batch_size: Batch size for processing patches
            patch_size: Size of patches for processing
            
        Returns:
            Upscaled PIL Image (typically 1024x1024) or None if failed
        """
        if not self.is_ready():
            logger.warning("Real-ESRGAN not ready, returning original image")
            return image
        
        # Use settings defaults if not provided
        if batch_size is None:
            batch_size = getattr(self.settings, 'upscale_batch_size', 4)
        if patch_size is None:
            patch_size = getattr(self.settings, 'upscale_patch_size', 192)
        
        try:
            # Check GPU memory before upscaling
            if torch.cuda.is_available():
                try:
                    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3  # GB
                    allocated_memory = torch.cuda.memory_allocated() / 1024**3  # GB
                    free_memory = gpu_memory - allocated_memory
                    
                    if free_memory < 4.0:  # Need at least 4GB for upscaling
                        logger.warning(f"Insufficient GPU memory for upscaling: {free_memory:.1f}GB free, need 4GB+")
                        logger.warning("Returning original image without upscaling")
                        return image
                except Exception as e:
                    logger.warning(f"Could not check GPU memory: {e}")
            
            # Upscale the image
            original_size = image.size
            sr_image = self.model.predict(image, batch_size=batch_size, patches_size=patch_size)
            upscaled_size = sr_image.size
            
            scale_factor = upscaled_size[0] / original_size[0]
            logger.info(f"Upscaled image: {original_size[0]}x{original_size[1]} → {upscaled_size[0]}x{upscaled_size[1]} ({scale_factor:.1f}x)")
            
            return sr_image
            
        except Exception as e:
            logger.error(f"Upscaling failed: {e}")
            logger.warning("Returning original image without upscaling")
            return image


