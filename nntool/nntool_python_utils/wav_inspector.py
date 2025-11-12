import matplotlib.pyplot as plt
import sys
import soundfile

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 wav_inspector.py <wav1> <wav2> ...")
        exit(1)

    wav_files = sys.argv[1:]

    if len(wav_files) > 1:
        fig, ax = plt.subplots(len(wav_files))
        for i, wav_file in enumerate(wav_files):
            audio, sr = soundfile.read(wav_file)
            ax[i].plot(audio, label=f"Audio {wav_file} (sr: {sr})")
            ax[i].set_title(f"Audio {wav_file} (sr: {sr})")
        plt.show()
    else:
        wav_file = wav_files[0]
        fig, ax = plt.subplots()
        audio, sr = soundfile.read(wav_file)
        ax.plot(audio, label=f"Audio {wav_file} (sr: {sr})")
        ax.set_title(f"Audio {wav_file} (sr: {sr})")
        plt.show()
