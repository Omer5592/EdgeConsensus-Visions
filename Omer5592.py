"""
=============================================================================
Project: Dynamic Multi-Engine Signal Processing Architecture (EdgeConsensus)
Author: Omer Giladi / עומר גלעדי
License: MIT License
Description:
    An open-source, edge-compatible framework for multi-modal transient 
    phenomena detection. This architecture uses parallel feature extraction 
    (Signature, Anomaly) and an asynchronous Selector Engine (Time-Lagged 
    Cross-Correlation) to isolate highly dynamic signals from complex, 
    stochastic backgrounds (clutter/noise).
=============================================================================
"""

import numpy as np
from typing import Tuple, Dict, Any
from collections import deque

class SignatureEngine:
    """
    Brain 1: Analyzes deterministic, high-frequency frequency modulations (Jitter/RPM).
    """
    def __init__(self, target_freq_band: Tuple[float, float], sampling_rate: int):
        self.target_band = target_freq_band
        self.fs = sampling_rate

    def extract_features(self, raw_signal_frame: np.ndarray) -> float:
        if len(raw_signal_frame) == 0:
            return 0.0
            
        # Vectorized Fast Fourier Transform (FFT) to find spectral stability
        fft_vals = np.abs(np.fft.rfft(raw_signal_frame))
        fft_freqs = np.fft.rfftfreq(len(raw_signal_frame), d=1/self.fs)
        
        # Vectorized isolation of the target environmental/mechanical band
        band_mask = (fft_freqs >= self.target_band[0]) & (fft_freqs <= self.target_band[1])
        band_power = fft_vals[band_mask]
        
        if len(band_power) == 0:
            return 0.0
            
        # Calculate Jitter / Frequency variance as a dynamic transient feature
        mean_power = np.mean(band_power)
        jitter = float(np.var(band_power) / (mean_power + 1e-6))
        return jitter


class AnomalyEngine:
    """
    Brain 2: Analyzes spatial energy radiance and amplitude fluctuations (Intensity/Contrast).
    """
    def __init__(self, baseline_threshold: float):
        self.threshold = baseline_threshold

    def extract_features(self, pixel_roi_frame: np.ndarray) -> float:
        if pixel_roi_frame.size == 0:
            return 0.0
            
        mean_intensity = np.mean(pixel_roi_frame)
        # Optimized with numerical stability epsilon to prevent NaN/Inf division
        contrast_fluctuation = float(np.std(pixel_roi_frame) / (mean_intensity + 1e-6))
        return contrast_fluctuation


class SelectorEngine:
    """
    Brain 3 & 4 (The Central Arbitrator): Executes cross-modal phase synchronization 
    via time-lagged cross-correlation to confirm structural kinematics.
    """
    def __init__(self, confirmation_threshold: float = 0.70, max_lag_frames: int = 15):
        self.threshold = confirmation_threshold
        self.max_lag = max_lag_frames

    def process_and_fuse(self, sig_history: np.ndarray, anomaly_history: np.ndarray) -> Tuple[bool, Dict[str, Any]]:
        """
        Calculates whether the frequency jitter and the spatial radiance modulation
        are phase-locked with a realistic physical time-lag (tau).
        """
        # Ensure we have enough historical context for the correlation window
        if len(sig_history) < self.max_lag or len(anomaly_history) < self.max_lag:
            return False, {"status": "Insufficient data window"}

        # Signal Normalization (Z-score) to cross-correlate purely on wave patterns
        sig_std = np.std(sig_history)
        anom_std = np.std(anomaly_history)
        
        if sig_std == 0 or anom_std == 0:
            return False, {"status": "Static signal matrix detected"}

        sig_norm = (sig_history - np.mean(sig_history)) / (sig_std + 1e-6)
        anom_norm = (anomaly_history - np.mean(anomaly_history)) / (anom_std + 1e-6)

        # Compute full cross-correlation matrix
        corr = np.correlate(sig_norm, anom_norm, mode='full')
        
        # Precise zero-lag alignment for asymmetrical or dynamic arrays
        center = len(anomaly_history) - 1
        
        # Look ahead into the propagation window (tau)
        valid_forward_lags = corr[center : center + self.max_lag]
        
        if len(valid_forward_lags) == 0:
            return False, {"status": "Correlation mapping error"}

        max_corr = float(np.max(valid_forward_lags))
        estimated_lag = int(np.argmax(valid_forward_lags))

        # Core Consensus Logic
        if max_corr >= self.threshold:
            return True, {
                "status": "Transient Event Confirmed",
                "correlation_score": round(max_corr, 3),
                "temporal_lag_frames": estimated_lag
            }

        return False, {
            "status": "Uncorrelated Environmental Noise",
            "correlation_score": round(max_corr, 3),
            "temporal_lag_frames": estimated_lag
        }


class ConsensusPipeline:
    """
    Real-Time Execution Wrapper: Simulates an active Edge AI data stream using sliding windows.
    """
    def __init__(self, sig_eng: SignatureEngine, anom_eng: AnomalyEngine, selector: SelectorEngine, window_size: int = 40):
        self.sig_eng = sig_eng
        self.anom_eng = anom_eng
        self.selector = selector
        # Using deque with maxlen for O(1) append/pop efficiency in real-time loops
        self.sig_stream = deque(maxlen=window_size)
        self.anom_stream = deque(maxlen=window_size)

    def update(self, raw_audio: np.ndarray, raw_video: np.ndarray) -> Tuple[bool, Dict[str, Any]]:
        # 1. Extract features in parallel
        sig_feat = self.sig_eng.extract_features(raw_audio)
        anom_feat = self.anom_eng.extract_features(raw_video)
        
        # 2. Feed the streaming queues
        self.sig_stream.append(sig_feat)
        self.anom_stream.append(anom_feat)
        
        # 3. Arbitrate consensus based on sliding window history
        return self.selector.process_and_fuse(np.array(self.sig_stream), np.array(self.anom_stream))


# =============================================================================
# Optimized Demonstration / Production Simulation Pipeline
# =============================================================================
if __name__ == "__main__":
    print("Initializing EdgeConsensus-Vision Pipeline...")
    print("Architectural Framework by Omer Giladi.\n")
    
    # Initialize components
    sig_engine = SignatureEngine(target_freq_band=(150.0, 400.0), sampling_rate=1000)
    anom_engine = AnomalyEngine(baseline_threshold=0.5)
    selector_engine = SelectorEngine(confirmation_threshold=0.75, max_lag_frames=10)
    
    pipeline = ConsensusPipeline(sig_engine, anom_engine, selector_engine, window_size=40)

    # Simulation parameters
    np.random.seed(42)
    stream_duration = 50
    true_lag = 3
    
    # Generate true underlying mathematical phenomenon
    base_phenomenon = np.sin(np.linspace(0, 10, stream_duration))
    
    # Brain 1: immediate response + noise
    audio_features = base_phenomenon + np.random.normal(0, 0.15, stream_duration)
    # Brain 2: True inertia propagation delay (No np.roll distortion)
    video_features = np.zeros_like(base_phenomenon)
    video_features[true_lag:] = base_phenomenon[:-true_lag]
    video_features += np.random.normal(0, 0.15, stream_duration)

    print("Simulating real-time Edge AI frame streaming...")
    confirmed_events_count = 0

    for frame in range(stream_duration):
        # Fake complex raw matrix inputs for the feature extraction simulation
        mock_audio_frame = np.random.normal(0, 1, 512) * (1 + audio_features[frame])
        mock_video_frame = np.random.normal(120, 15, (32, 32)) * (1 + video_features[frame])
        
        # Update pipeline frame-by-frame
        is_confirmed, telemetry = pipeline.update(mock_audio_frame, mock_video_frame)
        
        if is_confirmed:
            confirmed_events_count += 1
            print(f"[Frame {frame:02d}] Trigger Alert -> Score: {telemetry['correlation_score']}, Estimated Lag: {telemetry['temporal_lag_frames']}")

    print("\n--- Final Pipeline Report ---")
    print(f"Total Stream Frames Evaluated: {stream_duration}")
    print(f"Validated State Events Detected: {confirmed_events_count}")
    print("Status: System fully operational.")