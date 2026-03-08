import numpy as np
import librosa
import soundfile as sf

audio_path = "kayit.wav"
signal, fs = librosa.load(audio_path, sr=None)

signal = signal / np.max(np.abs(signal))

frame_size = int(0.02 * fs)
hop_size = int(0.01 * fs)

frames = librosa.util.frame(signal, frame_length=frame_size, hop_length=hop_size).T

window = np.hamming(frame_size)
frames = frames * window

energy = np.sum(frames**2, axis=1)

noise_frames = int(0.2 / 0.01)
noise_energy = np.mean(energy[:noise_frames])

threshold = 3 * noise_energy

vad = energy > threshold

hangover = 3
for i in range(len(vad)):
    if not vad[i]:
        if np.sum(vad[max(0,i-hangover):i]) > 0:
            vad[i] = True

speech_frames = frames[vad]
speech_signal = speech_frames.flatten()

sf.write("speech_only.wav", speech_signal, fs)

print("VAD tamamlandı.")