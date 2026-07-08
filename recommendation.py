import torch
import numpy as np

from models.cnn import EmotionCNN

device="cuda" if torch.cuda.is_available() else "cpu"

model=EmotionCNN()

model.load_state_dict(torch.load("emotion_model.pth"))

model.eval()

sample=np.load("sample.npy")

sample=torch.tensor(sample,dtype=torch.float32).unsqueeze(0)

prediction=model(sample)

emotion=torch.argmax(prediction).item()

labels=["Happy","Sad","Calm","Excited"]

print(labels[emotion])