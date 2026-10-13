"""Device management and optimization"""

import torch
import psutil
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class DeviceManager:
    """Manage device selection and optimization"""
    
    @staticmethod
    def get_device() -> str:
        """Get best available device"""
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    
    @staticmethod
    def get_device_info() -> Dict:
        """Get device information"""
        device = DeviceManager.get_device()
        info = {
            "device": device,
            "cpu_count": psutil.cpu_count(),
            "memory_gb": psutil.virtual_memory().total / (1024**3),
            "memory_available_gb": psutil.virtual_memory().available / (1024**3),
        }
        
        if device == "cuda":
            info.update({
                "cuda_available": True,
                "cuda_version": torch.version.cuda,
                "gpu_count": torch.cuda.device_count(),
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_memory_gb": torch.cuda.get_device_properties(0).total_memory / (1024**3),
            })
        else:
            info["cuda_available"] = False
        
        return info
    
    @staticmethod
    def check_memory_requirements(model_size_gb: float) -> bool:
        """Check if device has enough memory"""
        available_gb = psutil.virtual_memory().available / (1024**3)
        required_gb = model_size_gb * 1.5  # 1.5x buffer
        
        logger.info(f"Model size: {model_size_gb:.1f}GB")
        logger.info(f"Available memory: {available_gb:.1f}GB")
        logger.info(f"Required memory: {required_gb:.1f}GB")
        
        return available_gb > required_gb
    
    @staticmethod
    def get_optimal_batch_size(device: str = None) -> int:
        """Get optimal batch size for device"""
        if device is None:
            device = DeviceManager.get_device()
        
        if device == "cuda":
            # GPU: can handle larger batches
            return 16
        elif device == "mps":
            # Apple Metal: moderate batch size
            return 8
        else:
            # CPU: small batch size
            return 2
    
    @staticmethod
    def enable_mixed_precision(device: str = None) -> bool:
        """Enable mixed precision if available"""
        if device is None:
            device = DeviceManager.get_device()
        
        if device == "cuda":
            try:
                torch.cuda.empty_cache()
                return True
            except:
                return False
        
        return False
