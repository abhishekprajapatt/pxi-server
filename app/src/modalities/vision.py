"""Vision modality for image understanding"""

import torch
import torch.nn as nn
from typing import Optional
import numpy as np
from config import CONFIG


class VisionEncoder(nn.Module):
    """Simple vision encoder for image understanding"""
    
    def __init__(self, hidden_dim: int = None, patch_size: int = 16, image_size: int = 224):
        super().__init__()
        self.hidden_dim = hidden_dim or CONFIG['hidden_dim']
        self.patch_size = patch_size
        self.image_size = image_size
        
        num_patches = (image_size // patch_size) ** 2
        patch_dim = 3 * patch_size * patch_size  # RGB channels
        
        # Patch embedding
        self.patch_embed = nn.Linear(patch_dim, hidden_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, hidden_dim))
        
        # Vision transformer blocks
        self.transformer = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image: (batch_size, 3, height, width)
        Returns:
            embeddings: (batch_size, num_patches, hidden_dim)
        """
        batch_size, channels, height, width = image.shape
        
        # Extract patches
        patches = image.reshape(
            batch_size,
            channels,
            height // self.patch_size,
            self.patch_size,
            width // self.patch_size,
            self.patch_size
        )
        patches = patches.permute(0, 2, 4, 1, 3, 5).reshape(
            batch_size, -1, channels * self.patch_size * self.patch_size
        )
        
        # Embed patches
        embeddings = self.patch_embed(patches)
        embeddings = embeddings + self.pos_embed
        
        # Apply transformer
        embeddings = self.transformer(embeddings)
        
        return embeddings


class VisionModule(nn.Module):
    """Custom vision understanding module - analyzes images without external AI"""
    
    def __init__(self, hidden_dim: int = None):
        super().__init__()
        self.hidden_dim = hidden_dim or CONFIG.get('hidden_dim', 512)
        
    def analyze_image(self, image_path: str) -> dict:
        """Custom image analysis using numpy/PIL only"""
        try:
            from PIL import Image
            import numpy as np
            from scipy import ndimage
            
            image = Image.open(image_path)
            img_array = np.array(image)
            
            analysis = {}
            
            # 1. Basic properties
            analysis['width'] = image.size[0]
            analysis['height'] = image.size[1]
            analysis['mode'] = image.mode
            analysis['format'] = image.format or 'Unknown'
            
            # 2. Color distribution
            if img_array.ndim == 3:  # Color image
                analysis['dominant_colors'] = self._analyze_colors(img_array)
                analysis['is_color'] = True
            else:  # Grayscale
                analysis['is_color'] = False
            
            # 3. Brightness and contrast
            gray_array = np.mean(img_array[:,:,:3] if img_array.ndim == 3 else img_array, axis=2)
            analysis['avg_brightness'] = float(np.mean(gray_array))
            analysis['brightness_contrast'] = {
                'min': float(np.min(gray_array)),
                'max': float(np.max(gray_array)),
                'std': float(np.std(gray_array))
            }
            
            # 4. Edge detection (custom Sobel)
            analysis['edge_density'] = self._detect_edges(gray_array)
            
            # 5. Texture analysis (gradient magnitude)
            analysis['texture_complexity'] = self._analyze_texture(gray_array)
            
            # 6. Color histogram
            if img_array.ndim == 3:
                analysis['color_histogram'] = self._color_histogram(img_array)
            
            return analysis
        except Exception as e:
            return {'error': str(e)}
    
    def _analyze_colors(self, img_array: np.ndarray) -> dict:
        """Analyze color distribution"""
        colors = {}
        
        # Red channel
        red_mean = np.mean(img_array[:, :, 0])
        colors['red'] = float(red_mean)
        
        # Green channel
        green_mean = np.mean(img_array[:, :, 1])
        colors['green'] = float(green_mean)
        
        # Blue channel
        blue_mean = np.mean(img_array[:, :, 2])
        colors['blue'] = float(blue_mean)
        
        # Determine dominant color
        dominant = max([('red', red_mean), ('green', green_mean), ('blue', blue_mean)], key=lambda x: x[1])
        colors['dominant'] = dominant[0]
        colors['saturation'] = float(max(red_mean, green_mean, blue_mean) - min(red_mean, green_mean, blue_mean))
        
        return colors
    
    def _detect_edges(self, gray_array: np.ndarray) -> dict:
        """Detect edges using Sobel operator"""
        from scipy.ndimage import sobel
        
        # Sobel edge detection
        sx = sobel(gray_array, axis=0)
        sy = sobel(gray_array, axis=1)
        edge_magnitude = np.sqrt(sx**2 + sy**2)
        
        # Edge density (percentage of edges)
        edge_threshold = np.percentile(edge_magnitude, 75)
        edge_pixels = np.sum(edge_magnitude > edge_threshold)
        total_pixels = gray_array.shape[0] * gray_array.shape[1]
        edge_density = float(edge_pixels / total_pixels)
        
        return {
            'density': edge_density,
            'avg_magnitude': float(np.mean(edge_magnitude)),
            'max_magnitude': float(np.max(edge_magnitude))
        }
    
    def _analyze_texture(self, gray_array: np.ndarray) -> dict:
        """Analyze texture complexity using gradient magnitude"""
        gy, gx = np.gradient(gray_array)
        gradient_magnitude = np.sqrt(gx**2 + gy**2)
        
        return {
            'complexity': float(np.mean(gradient_magnitude)),
            'variance': float(np.var(gradient_magnitude)),
            'max_gradient': float(np.max(gradient_magnitude))
        }
    
    def _color_histogram(self, img_array: np.ndarray) -> dict:
        """Analyze color histogram"""
        bins = 32
        hist_r = np.histogram(img_array[:, :, 0], bins=bins, range=(0, 256))[0]
        hist_g = np.histogram(img_array[:, :, 1], bins=bins, range=(0, 256))[0]
        hist_b = np.histogram(img_array[:, :, 2], bins=bins, range=(0, 256))[0]
        
        return {
            'peaks_red': int(np.argmax(hist_r)),
            'peaks_green': int(np.argmax(hist_g)),
            'peaks_blue': int(np.argmax(hist_b)),
            'distribution': 'analyzed'
        }
    
    def _generate_description(self, analysis: dict) -> str:
        """Generate human-readable description from analysis"""
        if 'error' in analysis:
            return f"Image analysis error: {analysis['error']}"
        
        desc = []
        desc.append(f"Image: {analysis['width']}×{analysis['height']} pixels ({analysis['format']})")
        
        # Brightness description
        brightness = analysis['avg_brightness']
        if brightness > 200:
            brightness_desc = "very bright"
        elif brightness > 150:
            brightness_desc = "bright"
        elif brightness > 100:
            brightness_desc = "medium brightness"
        elif brightness > 50:
            brightness_desc = "dark"
        else:
            brightness_desc = "very dark"
        
        # Color description
        if analysis['is_color']:
            colors = analysis['dominant_colors']
            saturation = colors['saturation']
            if saturation > 100:
                saturation_desc = "highly saturated colors"
            elif saturation > 50:
                saturation_desc = "saturated colors"
            else:
                saturation_desc = "muted colors"
            desc.append(f"{brightness_desc}, {saturation_desc}, dominated by {colors['dominant'].upper()}")
        else:
            desc.append(f"{brightness_desc} grayscale")
        
        # Complexity description
        texture = analysis['texture_complexity']
        if texture['complexity'] > 50:
            complexity_desc = "high detail/texture"
        elif texture['complexity'] > 20:
            complexity_desc = "moderate detail"
        else:
            complexity_desc = "low detail/smooth"
        
        edges = analysis['edge_density']
        if edges['density'] > 0.3:
            edge_desc = "many edges/distinct features"
        elif edges['density'] > 0.1:
            edge_desc = "moderate edges/objects"
        else:
            edge_desc = "smooth/uniform areas"
        
        desc.append(f"Complexity: {complexity_desc}, {edge_desc}")
        
        return " | ".join(desc)
        
    def forward(self, image_path: str) -> str:
        """Analyze image and return description"""
        try:
            analysis = self.analyze_image(image_path)
            description = self._generate_description(analysis)
            return description
        except Exception as e:
            return f"Image analysis error: {str(e)}"
