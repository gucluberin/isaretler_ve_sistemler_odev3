import numpy as np
import librosa
import matplotlib.pyplot as plt

audio_path = "speech_only.wav"

signal, fs = librosa.load(audio_path, sr=None)

frame_size = int(0.02 * fs)
hop_size = int(0.01 * fs)

frames = librosa.util.frame(signal, frame_length=frame_size, hop_length=hop_size).T

window = np.hamming(frame_size)
frames = frames * window

energy = np.sum(frames**2, axis=1)

zcr = librosa.feature.zero_crossing_rate(signal,
                                          frame_length=frame_size,
                                          hop_length=hop_size)[0]

T_energy = np.mean(energy)
T_zcr = np.mean(zcr)

voiced = []
unvoiced = []

for e,z in zip(energy,zcr):
    if z < T_zcr and e > T_energy:
        voiced.append(1)
    else:
        unvoiced.append(1)

time = np.arange(len(signal))/fs

plt.figure(figsize=(10,6))

plt.subplot(3,1,1)
plt.plot(time, signal)
plt.title("Speech Signal")

plt.subplot(3,1,2)
plt.plot(energy)
plt.title("Energy")

plt.subplot(3,1,3)
plt.plot(zcr)
plt.title("Zero Crossing Rate")

plt.tight_layout()
plt.show()
# -------- Voiced / Unvoiced renkli gösterim --------

time = np.arange(len(signal)) / fs

plt.figure(figsize=(12,4))

for i in range(len(energy)):
    
    start = i * hop_size
    end = start + frame_size
    
    if end > len(signal):
        break
    
    # Voiced: enerji yüksek, ZCR düşük
    if zcr[i] < T_zcr and energy[i] > T_energy:
        plt.axvspan(start/fs, end/fs, color='green', alpha=0.3)
    
    # Unvoiced: ZCR yüksek
    else:
        plt.axvspan(start/fs, end/fs, color='yellow', alpha=0.3)

plt.plot(time, signal, color='black')
plt.title("Voiced (Green) / Unvoiced (Yellow) Regions")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")

plt.show()
# -------- FINAL GRAFIK (4 SUBPLOT) --------

time = np.arange(len(signal)) / fs

plt.figure(figsize=(12,10))

# 1 Speech signal
plt.subplot(4,1,1)
plt.plot(time, signal)
plt.title("Speech Signal")

# 2 Energy
plt.subplot(4,1,2)
plt.plot(energy)
plt.title("Short Time Energy")

# 3 ZCR
plt.subplot(4,1,3)
plt.plot(zcr)
plt.title("Zero Crossing Rate")

# 4 Voiced / Unvoiced
plt.subplot(4,1,4)

for i in range(len(zcr)):

    start = i * hop_size
    end = start + frame_size

    if end >= len(signal):
        break

    if energy[i] > T_energy and zcr[i] < T_zcr:
        plt.axvspan(start/fs, end/fs, color="green", alpha=0.3)
    else:
        plt.axvspan(start/fs, end/fs, color="yellow", alpha=0.3)

plt.plot(time, signal, color="black", linewidth=1)
plt.title("Voiced (Green) / Unvoiced (Yellow)")

plt.tight_layout()
plt.show()
plt.figure(figsize=(12,4))

time = np.arange(len(signal)) / fs

for i in range(len(zcr)):

    start = i * hop_size
    end = start + frame_size

    if end >= len(signal):
        break

    if energy[i] > T_energy and zcr[i] < T_zcr:
        plt.axvspan(start/fs, end/fs, color="green", alpha=0.3)

    else:
        plt.axvspan(start/fs, end/fs, color="yellow", alpha=0.3)

plt.plot(time, signal, color="black")

plt.title("Voiced (Green) / Unvoiced (Yellow)")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")

plt.show()