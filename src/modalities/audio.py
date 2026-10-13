"""Audio processing modality"""

import torch
import torch.nn as nn
from typing import Optional, List, Tuple
import numpy as np
from config import CONFIG


class MelSpectrogramExtractor(nn.Module):
    """Convert audio to mel spectrogram"""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 128,
        n_fft: int = 400,
        hop_length: int = 160,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        
    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Convert audio waveform to mel spectrogram
        
        Args:
            audio: (batch_size, seq_len) audio waveform
        Returns:
            mel_spec: (batch_size, n_mels, time_steps)
        """
        # Placeholder: simple feature extraction
        # TODO: Implement proper mel spectrogram conversion
        batch_size, seq_len = audio.shape
        time_steps = seq_len // self.hop_length
        
        mel_spec = torch.randn(batch_size, self.n_mels, time_steps)
        return mel_spec


class AudioEncoder(nn.Module):
    """Encode audio to embeddings"""
    
    def __init__(self, hidden_dim: int = None, n_mels: int = 128):
        super().__init__()
        self.hidden_dim = hidden_dim or CONFIG['hidden_dim']
        
        self.mel_extractor = MelSpectrogramExtractor(n_mels=n_mels)
        
        # Conv layers for audio feature extraction
        self.conv_layers = nn.Sequential(
            nn.Conv1d(n_mels, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(512, hidden_dim, kernel_size=3, padding=1),
        )
        
    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Args:
            audio: (batch_size, seq_len)
        Returns:
            embeddings: (batch_size, hidden_dim, time_steps)
        """
        mel_spec = self.mel_extractor(audio)
        embeddings = self.conv_layers(mel_spec)
        return embeddings


class AudioModule(nn.Module):
    """Custom audio processing module - analyzes audio without external AI"""
    
    def __init__(self, hidden_dim: int = None, sample_rate: int = 16000):
        super().__init__()
        self.hidden_dim = hidden_dim or CONFIG.get('hidden_dim', 512)
        self.sample_rate = sample_rate
        
    def analyze_audio(self, audio_path: str) -> dict:
        """Custom audio analysis using scipy.io.wavfile and FFT"""
        try:
            import scipy.io.wavfile as wavfile
            from scipy.fft import fft
            import numpy as np
            
            # Read audio file
            sample_rate, audio_data = wavfile.read(audio_path)
            
            # Handle stereo -> mono
            if audio_data.ndim > 1:
                audio_data = np.mean(audio_data, axis=1)
            
            # Normalize to [-1, 1]
            if audio_data.dtype == np.int16:
                audio_data = audio_data.astype(float) / 32768.0
            elif audio_data.dtype == np.int32:
                audio_data = audio_data.astype(float) / 2147483648.0
            
            analysis = {}
            
            # 1. Basic properties
            analysis['sample_rate'] = sample_rate
            analysis['duration_seconds'] = len(audio_data) / sample_rate
            analysis['num_samples'] = len(audio_data)
            
            # 2. Amplitude analysis
            analysis['peak_amplitude'] = float(np.max(np.abs(audio_data)))
            analysis['rms_amplitude'] = float(np.sqrt(np.mean(audio_data**2)))
            analysis['mean_amplitude'] = float(np.mean(np.abs(audio_data)))
            
            # 3. Frequency analysis using FFT
            analysis['frequency_content'] = self._analyze_frequencies(audio_data, sample_rate)
            
            # 4. Silence detection
            analysis['silence_ratio'] = self._detect_silence(audio_data)
            
            # 5. Sound patterns
            analysis['sound_characteristics'] = self._analyze_sound_patterns(audio_data)
            
            # 6. Spectral analysis
            analysis['spectral_analysis'] = self._spectral_analysis(audio_data, sample_rate)
            
            return analysis
        except Exception as e:
            return {'error': str(e)}
    
    def _analyze_frequencies(self, audio_data: np.ndarray, sample_rate: int) -> dict:
        """Analyze frequency content using FFT"""
        from scipy.fft import fft
        import numpy as np
        
        # Compute FFT
        fft_result = np.abs(fft(audio_data))
        freqs = np.fft.fftfreq(len(audio_data), 1/sample_rate)
        
        # Only positive frequencies
        positive_idx = freqs > 0
        fft_result = fft_result[positive_idx]
        freqs = freqs[positive_idx]
        
        # Find dominant frequencies
        top_indices = np.argsort(fft_result)[-5:]  # Top 5 frequency components
        top_freqs = [float(freqs[i]) for i in top_indices if fft_result[i] > np.max(fft_result) * 0.1]
        
        return {
            'dominant_frequencies': sorted(top_freqs, reverse=True),
            'frequency_range': (float(np.min(freqs[freqs > 0])), float(np.max(freqs))),
            'spectral_centroid': self._spectral_centroid(fft_result, freqs)
        }
    
    def _spectral_centroid(self, magnitude: np.ndarray, freqs: np.ndarray) -> float:
        """Calculate spectral centroid"""
        import numpy as np
        return float(np.sum(freqs * magnitude) / np.sum(magnitude))
    
    def _detect_silence(self, audio_data: np.ndarray) -> float:
        """Detect ratio of silence in audio"""
        import numpy as np
        
        # Silence threshold (RMS based)
        rms = np.sqrt(np.mean(audio_data**2))
        silence_threshold = rms * 0.1
        
        silent_samples = np.sum(np.abs(audio_data) < silence_threshold)
        total_samples = len(audio_data)
        
        return float(silent_samples / total_samples)
    
    def _analyze_sound_patterns(self, audio_data: np.ndarray) -> dict:
        """Analyze sound characteristics and patterns"""
        import numpy as np
        
        # Detect speech-like characteristics
        # Speech typically has energy in 80-400 Hz range, with variations
        
        # Zero crossing rate (indicates type of sound)
        zero_crossings = np.sum(np.abs(np.diff(np.sign(audio_data)))) / 2
        zcr = zero_crossings / len(audio_data)
        
        # Energy distribution
        energy_per_frame = self._frame_energy(audio_data)
        energy_variance = np.var(energy_per_frame)
        
        return {
            'zero_crossing_rate': float(zcr),
            'energy_variance': float(energy_variance),
            'likely_content': self._guess_content_type(zcr, energy_variance)
        }
    
    def _frame_energy(self, audio_data: np.ndarray, frame_size: int = 512) -> np.ndarray:
        """Calculate energy for each frame"""
        import numpy as np
        
        num_frames = len(audio_data) // frame_size
        energy = np.zeros(num_frames)
        
        for i in range(num_frames):
            frame = audio_data[i*frame_size:(i+1)*frame_size]
            energy[i] = np.sum(frame**2)
        
        return energy
    
    def _guess_content_type(self, zcr: float, energy_variance: float) -> str:
        """Guess what type of audio content this is"""
        if zcr > 0.1 and energy_variance > 0.01:
            return "likely_speech_or_music"
        elif zcr < 0.05 and energy_variance < 0.001:
            return "likely_silence_or_noise"
        elif energy_variance > 0.05:
            return "likely_music_or_complex_sound"
        else:
            return "likely_steady_tone_or_simple_sound"
    
    def _spectral_analysis(self, audio_data: np.ndarray, sample_rate: int) -> dict:
        """Perform spectral analysis"""
        from scipy.signal import spectrogram
        import numpy as np
        
        f, t, Sxx = spectrogram(audio_data, sample_rate, nperseg=256)
        
        return {
            'has_spectrum': True,
            'frequency_bands_analyzed': len(f),
            'time_resolution': float(t[-1] - t[0]) if len(t) > 1 else 0
        }
    
    def _generate_description(self, analysis: dict) -> str:
        """Generate human-readable description from analysis"""
        if 'error' in analysis:
            return f"Audio analysis error: {analysis['error']}"
        
        desc = []
        
        # Duration
        duration = analysis['duration_seconds']
        desc.append(f"Audio: {duration:.1f} seconds ({int(analysis['num_samples'])} samples)")
        
        # Amplitude
        peak = analysis['peak_amplitude']
        if peak > 0.9:
            amplitude_desc = "very loud"
        elif peak > 0.5:
            amplitude_desc = "loud"
        elif peak > 0.2:
            amplitude_desc = "moderate volume"
        else:
            amplitude_desc = "quiet"
        
        desc.append(f"{amplitude_desc}, RMS: {analysis['rms_amplitude']:.3f}")
        
        # Silence
        silence = analysis['silence_ratio']
        if silence > 0.7:
            silence_desc = "mostly silent with speech"
        elif silence > 0.3:
            silence_desc = "moderate silence/pauses"
        else:
            silence_desc = "continuous sound"
        
        # Content type
        sound_type = analysis['sound_characteristics']['likely_content']
        
        desc.append(f"{silence_desc}, {sound_type.replace('_', ' ')}")
        
        # Frequency info
        freq_content = analysis['frequency_content']
        if freq_content['dominant_frequencies']:
            top_freq = freq_content['dominant_frequencies'][0]
            desc.append(f"Dominant frequency: ~{int(top_freq)} Hz")
        
        return " | ".join(desc)
    
    def forward(self, audio_path: str) -> str:
        """Analyze audio and return description"""
        try:
            analysis = self.analyze_audio(audio_path)
            description = self._generate_description(analysis)
            return description
        except Exception as e:
            return f"Audio analysis error: {str(e)}"
