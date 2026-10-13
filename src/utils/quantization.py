"""Model quantization for faster inference"""

import torch
import torch.nn as nn
from typing import Optional


class Quantizer(nn.Module):
    """Quantize model to INT8 for faster inference and smaller size"""
    
    def __init__(self, bits: int = 8):
        super().__init__()
        self.bits = bits
        self.scale = None
        self.zero_point = None
        
    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        """Quantize tensor to INT8"""
        if self.bits == 8:
            q_min = -128
            q_max = 127
        elif self.bits == 4:
            q_min = -8
            q_max = 7
        else:
            return x
        
        # Calculate scale and zero point
        x_min = x.min()
        x_max = x.max()
        self.scale = (x_max - x_min) / (q_max - q_min)
        self.zero_point = -x_min / self.scale - q_min
        
        # Quantize
        x_q = torch.clamp((x / self.scale + self.zero_point).round(), q_min, q_max)
        
        return x_q.to(torch.int8)
    
    def dequantize(self, x_q: torch.Tensor) ->torch.Tensor:
        """Dequantize from INT8 back to float"""
        if self.scale is None or self.zero_point is None:
            return x_q.float()
        
        x = (x_q.float() - self.zero_point) * self.scale
        return x
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Quantize and dequantize (for demonstration)"""
        x_q = self.quantize(x)
        x_dq = self.dequantize(x_q)
        return x_dq
    
    @staticmethod
    def quantize_model(model: nn.Module, bits: int = 8) -> float:
        """
        Estimate size reduction from quantization
        
        Args:
            model: the model to quantize
            bits: quantization bits
        Returns:
            compression_ratio: size reduction ratio
        """
        total_params = sum(p.numel() for p in model.parameters())
        original_size_mb = total_params * 4 / (1024**2)  # FP32
        quantized_size_mb = total_params * (bits / 8) / (1024**2)
        compression_ratio = original_size_mb / quantized_size_mb
        
        print(f"Original size: {original_size_mb:.1f}MB (FP32)")
        print(f"Quantized size: {quantized_size_mb:.1f}MB (INT{bits})")
        print(f"Compression ratio: {compression_ratio:.1f}x")
        
        return compression_ratio
