"""
Script to generate a simple alarm.wav file.
Run this script once to create the alarm sound file.
"""

import numpy as np
import wave
import struct

def generate_alarm_sound(filename="alarm.wav", duration=2.0, sample_rate=44100):
    """
    Generate a beeping alarm sound.
    
    Args:
        filename: Output WAV file name
        duration: Duration of the sound in seconds
        sample_rate: Sample rate in Hz
    """
    # Generate a beeping tone (alternating high and low frequency)
    num_samples = int(sample_rate * duration)
    samples = []
    
    frequency1 = 800  # Hz
    frequency2 = 1000  # Hz
    
    for i in range(num_samples):
        # Create alternating beep pattern
        if (i // (sample_rate // 4)) % 2 == 0:
            freq = frequency1
        else:
            freq = frequency2
        
        # Generate sine wave
        t = float(i) / sample_rate
        value = np.sin(2 * np.pi * freq * t)
        
        # Apply envelope (fade in/out)
        envelope = 1.0
        if i < sample_rate * 0.1:
            envelope = i / (sample_rate * 0.1)  # Fade in
        elif i > num_samples - sample_rate * 0.1:
            envelope = (num_samples - i) / (sample_rate * 0.1)  # Fade out
        
        value *= envelope * 0.5  # Reduce volume
        samples.append(value)
    
    # Normalize
    max_val = max(abs(s) for s in samples)
    if max_val > 0:
        samples = [s / max_val for s in samples]
    
    # Convert to 16-bit integers
    samples = [int(s * 32767) for s in samples]
    
    # Write WAV file
    with wave.open(filename, 'w') as wav_file:
        wav_file.setnchannels(1)  # Mono
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_rate)
        
        for sample in samples:
            wav_file.writeframes(struct.pack('<h', sample))
    
    print(f"Alarm sound generated: {filename}")


if __name__ == "__main__":
    generate_alarm_sound("alarm.wav", duration=2.0)

