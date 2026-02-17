! pip install google-genai
! pip install Pillow
! pip install transformers datasets sounddevice
! pip install torch torchvision

from google import genai
from PIL import Image
from google.genai import types
import sounddevice as sd
from transformers import pipeline
import re

f = open("keys/.gemini.txt")
key = f.read()

client = genai.Client(api_key=key)

with open('images/image_2.jpeg', 'rb') as f:
  image_bytes = f.read()
    
context = [
    types.Part.from_bytes(
        data=image_bytes,
        mime_type='image/jpeg',
    ),
    types.Part.from_text(
        text="""You are an object detector AI Assistant. do object detection and provide text output about the labels detected and their counts. 
        do not provide bounding box details."""
    )
]

response = client.models.generate_content(
    model="gemini-3-flash-preview",
    contents=context,
)

res_text = response.text

res_text = re.sub(r'[^A-Za-z0-9\s]', ' ', res_text)
res_text = re.sub(r'\s+', ' ', res_text)

print(res_text.strip())

# text to speech conversion throwing error
#narrator = pipeline(
#    task="text-to-speech",
#    model="microsoft/speecht5_tts"
#)
#speech = narrator(text)
#
#sd.play(speech["audio"], speech["sampling_rate"])
#sd.wait()

