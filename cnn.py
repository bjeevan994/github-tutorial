import torch
import torch.nn as nn

class EmotionCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.conv1 = nn.Conv1d(32,64,3,padding=1)

        self.conv2 = nn.Conv1d(64,128,3,padding=1)

        self.pool = nn.MaxPool1d(2)

        self.relu = nn.ReLU()

        self.fc1 = nn.Linear(128*32,256)

        self.fc2 = nn.Linear(256,4)

        self.dropout = nn.Dropout(0.5)

    def forward(self,x):

        x=self.relu(self.conv1(x))

        x=self.pool(x)

        x=self.relu(self.conv2(x))

        x=self.pool(x)

        x=x.view(x.size(0),-1)

        x=self.dropout(self.relu(self.fc1(x)))

        x=self.fc2(x)

        return x