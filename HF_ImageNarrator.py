!pip install Pillow
!pip install matplotlib
!pip install transformers
!pip install torch torchvision
!pip install datasets soundfile librosa
!pip install transformers datasets sounddevice

from transformers import pipeline
from PIL import Image
from collections import Counter
from IPython.display import Audio
import sounddevice as sd

test_img = Image.open("images/image_2.jpeg")

obj_detector_model = pipeline(
    task="object-detection",
    model="facebook/detr-resnet-50"
)

detections_res = obj_detector_model(test_img)
#print(detections_res[:])

labels_list = [
    det["label"]
    for det in detections_res
]

lable_counts = Counter(labels_list)
print(lable_counts)

text = "object detected " + ", ".join(f"{val} {key}{'s' if val != 1 else ''}" for key, val in lable_counts.items())
print(text)


narrator = pipeline(
    task="text-to-speech",
    model="suno/bark-small",
)

speech = narrator(text)

sd.play(speech["audio"], speech["sampling_rate"])
sd.wait()
