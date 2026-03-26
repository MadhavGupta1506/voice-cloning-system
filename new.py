from TTS.api import TTS
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")

# Generate speech by cloning a voice using default settings





# tts.tts_to_file(
#   text="प्रधानमंत्री नरेंद्र मोदी द्वारा उद्धृत संस्कृत श्लोक \"अङ्गेन गात्रं नयनेन वक्त्रं, न्यायेन राज्यं लवणेन भोज्यम्\" का अर्थ है कि जिस प्रकार विभिन्न अंगों से शरीर, आँखों से चेहरा और नमक से भोजन की सार्थकता (महत्व) है, उसी प्रकार न्याय (Justice) से ही शासन या राज्य की सार्थकता होती है। यह श्लोक सुशासन और न्यय के महत्व को दर्शाता है।",
#   file_path="output.wav",
#   speaker_wav=["/home/webkorps/Python/Trial-voice/akshay/AkshayKumar_1.wav", "/home/webkorps/Python/Trial-voice/akshay/AkshayKumar_2.wav", "/home/webkorps/Python/Trial-voice/akshay/AkshayKumar_3.wav", "/home/webkorps/Python/Trial-voice/akshay/AkshayKumar_4.wav", "/home/webkorps/Python/Trial-voice/akshay/AkshayKumar_5.wav"],
#   language="hi"
# )





speaker_wav=["/home/webkorps/Python/Trial-voice/akshay/AkshayKumar_1.wav", "/home/webkorps/Python/Trial-voice/akshay/AkshayKumar_2.wav", "/home/webkorps/Python/Trial-voice/akshay/AkshayKumar_3.wav", "/home/webkorps/Python/Trial-voice/akshay/AkshayKumar_4.wav", "/home/webkorps/Python/Trial-voice/akshay/AkshayKumar_5.wav"]

def text_splitter(text, max_length=200):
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
    from concurrent.futures import ThreadPoolExecutor
    output_path = "akoutput"
    
    # Text splitting timing step
    t0_split = time.time()
    chunks = text_splitter(text)
    t1_split = time.time()
    split_time = round(t1_split - t0_split, 4)
    print(f"\n[TIMING] Text split into {len(chunks)} chunks in {split_time}s")
    
    def process_chunk(chunk, count):
        if not chunk:
            return None
            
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
        
        return file_name, chunk, processing_time

    # Parallel Processing of chunks, allowing up to 4 parallel TTS tasks 
    # while preserving sequential order to the frontend streaming generator!
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = []
        for count, chunk in enumerate(chunks):
            if chunk:
                futures.append(executor.submit(process_chunk, chunk, count))
                
        # We must yield to the web socket strictly in chronological order 
        # so playback doesn't jumble up
        for future in futures:
            result = future.result()
            if result:
                file_name, chunk_text, processing_time = result
                yield file_name, chunk_text, processing_time
text="प्रधानमंत्री नरेंद्र मोदी द्वारा उद्धृत संस्कृत श्लोक \"अङ्गेन गात्रं नयनेन वक्त्रं, न्यायेन राज्यं लवणेन भोज्यम्\" का अर्थ है कि जिस प्रकार विभिन्न अंगों से शरीर, आँखों से चेहरा और नमक से भोजन की सार्थकता (महत्व) है, उसी प्रकार न्याय (Justice) से ही शासन या राज्य की सार्थकता होती है। यह श्लोक सुशासन और न्यय के महत्व को दर्शाता है।"
if __name__ == "__main__":
    # Consume the generator to ensure files are actually generated when running script directly
    list(speech_generation(text, speaker_wav))