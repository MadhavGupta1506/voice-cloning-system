import os
from TTS.api import TTS
tts = TTS(
    model_path="/home/webkorps/Python/Trial-voice/hindi-tts-finetuned",
    config_path="/home/webkorps/Python/Trial-voice/hindi-tts-finetuned/config.json"
).to("cpu")



folder_path = "/home/webkorps/Python/Trial-voice/chunks"

speaker_wav = []

for root, _, files in os.walk(folder_path):
    for file in files:
        if file.endswith(".wav"):
            speaker_wav.append(os.path.join(root, file))

speaker_wav.sort()


import re

def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[#@*^~<>\\|=+_%]', '', text)
    return text.strip()


def text_splitter(text, max_length=180):
    text = clean_text(text)
    sentences = text.split()
    chunks = []
    current_chunk = ""

    for word in sentences:
        if(len(current_chunk) + len(word) + 1 <= max_length):
            current_chunk+=word+" "
        else:
            chunks.append(current_chunk.strip())
            current_chunk=word+" "
    if(current_chunk):
        chunks.append(current_chunk.strip())
    
    return chunks

def speech_generation(text, speaker_wav_paths):
    import time
    output_path = "akoutput"
    count = 0
    
    # Text splitting timing step
    t0_split = time.time()
    chunks = text_splitter(text)
    t1_split = time.time()
    split_time = round(t1_split - t0_split, 4)
    print(f"\n[TIMING] Text split into {len(chunks)} chunks in {split_time}s")
    
    for chunk in chunks:
        if not chunk:
            continue
            
        start_time = time.time()
        file_name = f"{output_path}{count}.wav"
        
        print(f"[TIMING] ---> Starting Inference calculation for audio chunk {count} (length: {len(chunk)} characters)...")
        
        tts.tts_to_file(
            text=chunk,
            file_path=file_name,
            speaker_wav=speaker_wav_paths,
            language="hi"
        )
        
        end_time = time.time()
        processing_time = round(end_time - start_time, 3)
        print(f"[TIMING] <--- Completed TTS chunk {count} locally in exact {processing_time}s!")
        
        yield file_name, chunk, processing_time
        count += 1
text="प्रधानमंत्री नरेंद्र मोदी द्वारा उद्धृत संस्कृत श्लोक \"अङ्गेन गात्रं नयनेन वक्त्रं, न्यायेन राज्यं लवणेन भोज्यम्\" का अर्थ है कि जिस प्रकार विभिन्न अंगों से शरीर, आँखों से चेहरा और नमक से भोजन की सार्थकता (महत्व) है, उसी प्रकार न्याय (Justice) से ही शासन या राज्य की सार्थकता होती है। यह श्लोक सुशासन और न्यय के महत्व को दर्शाता है।"
if __name__ == "__main__":
    # Consume the generator to ensure files are actually generated when running script directly
    list(speech_generation(text, speaker_wav))