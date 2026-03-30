import os
import torch
import torchaudio
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts

print("Loading model...")
config = XttsConfig()
config.load_json("/home/webkorps/Python/Trial-voice/hindi-tts-finetuned/config.json")
model = Xtts.init_from_config(config)
model.load_checkpoint(config, checkpoint_dir="/home/webkorps/Python/Trial-voice/hindi-tts-finetuned/", use_deepspeed=True)
model.cuda()

print("Computing speaker latents...")
gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(audio_path=speaker_wav)

folder_path = "/home/webkorps/Python/Trial-voice/chunks"

speaker_wav = []

for root, _, files in os.walk(folder_path):
    for file in files:
        if file.endswith(".wav"):
            speaker_wav.append(os.path.join(root, file))

speaker_wav.sort()

get_conditioning_latents(audio_path=speaker_wav)

print("Inference...")
out = model.inference(
    "प्रधानमंत्री नरेंद्र मोदी द्वारा उद्धृत संस्कृत श्लोक \"अङ्गेन गात्रं नयनेन वक्त्रं, न्यायेन राज्यं लवणेन भोज्यम्\" का अर्थ है कि जिस प्रकार विभिन्न अंगों से शरीर, आँखों से चेहरा और नमक से भोजन की सार्थकता (महत्व) है, उसी प्रकार न्याय (Justice) से ही शासन या राज्य की सार्थकता होती है। यह श्लोक सुशासन और न्यय के महत्व को दर्शाता है।",
    "hi",
    gpt_cond_latent,
    speaker_embedding,
    temperature=0.7, # Add custom parameters here
)
torchaudio.save("xtts.wav", torch.tensor(out["wav"]).unsqueeze(0), 24000)