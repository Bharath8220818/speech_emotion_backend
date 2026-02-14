import io
import base64
import numpy as np
import librosa
import matplotlib.pyplot as plt
from pathlib import Path
import tempfile

def generate_spectrogram_base64(audio_bytes: bytes, sr: int = 22050) -> str:
    """
    Generate a Mel spectrogram from audio bytes and return as base64 string.
    
    Args:
        audio_bytes: Raw audio file bytes
        sr: Sample rate
        
    Returns:
        Base64 encoded PNG image of the spectrogram
    """
    # Write bytes to temporary file
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name
    
    try:
        # Load audio
        y, sr = librosa.load(tmp_path, sr=sr, duration=10)  # Max 10 seconds
        
        # Compute Mel spectrogram
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, n_fft=1024, hop_length=256)
        mel_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Create figure without padding
        fig, ax = plt.subplots(figsize=(12, 6), dpi=100)
        
        # Display spectrogram
        img = librosa.display.specshow(
            mel_db,
            sr=sr,
            hop_length=256,
            x_axis='time',
            y_axis='mel',
            ax=ax,
            cmap='magma'
        )
        
        # Labels and title
        ax.set_title('Mel Spectrogram', fontsize=16, fontweight='bold', pad=10)
        ax.set_xlabel('Time (s)', fontsize=12)
        ax.set_ylabel('Frequency (Hz)', fontsize=12)
        
        # Add colorbar
        cbar = fig.colorbar(img, ax=ax, format='%+2.0f dB')
        cbar.set_label('Power (dB)', fontsize=12)
        
        # Tight layout
        plt.tight_layout()
        
        # Save to bytes buffer
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', facecolor='white')
        buf.seek(0)
        plt.close(fig)
        
        # Convert to base64
        img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        return img_base64
        
    finally:
        # Clean up temp file
        Path(tmp_path).unlink(missing_ok=True)
