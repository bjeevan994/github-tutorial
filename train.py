import numpy as np

import torch

from torch.utils.data import DataLoader

from models.cnn import EmotionCNN

from utils.dataset import EEGDataset

X=np.load("dataset/X.npy")

y=np.load("dataset/y.npy")

dataset=EEGDataset(X,y)

loader=DataLoader(dataset,batch_size=32,shuffle=True)

device="cuda" if torch.cuda.is_available() else "cpu"

model=EmotionCNN().to(device)

criterion=torch.nn.CrossEntropyLoss()

optimizer=torch.optim.Adam(model.parameters(),lr=0.001)

epochs=20

for epoch in range(epochs):

    total_loss=0

    correct=0

    total=0

    for x,label in loader:

        x=x.to(device)

        label=label.to(device)

        optimizer.zero_grad()

        output=model(x)

        loss=criterion(output,label)

        loss.backward()

        optimizer.step()

        total_loss+=loss.item()

        _,pred=torch.max(output,1)

        correct+=(pred==label).sum().item()

        total+=label.size(0)

    print(epoch,total_loss,correct/total)

torch.save(model.state_dict(),"emotion_model.pth")