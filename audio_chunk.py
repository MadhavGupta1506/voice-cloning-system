from pydub import AudioSegment
import os

# Input file
input_wav = "/home/webkorps/Python/Trial-voice/akshay/ak.wav"

# Output folder
output_folder = "chunks"
os.makedirs(output_folder, exist_ok=True)

# Load audio
audio = AudioSegment.from_wav(input_wav)

# Chunk length in milliseconds (10 sec)
chunk_length_ms = 10 * 1000

# Split and export
for i, start in enumerate(range(0, len(audio), chunk_length_ms)):
    chunk = audio[start:start + chunk_length_ms]
    chunk_name = os.path.join(output_folder, f"chunk_{i}.wav")
    chunk.export(chunk_name, format="wav")

print("Done splitting!")