import numpy as np
import torch
from torch.utils.data import Dataset

class EEGDataset(Dataset):

    def __init__(self,data,labels):

        self.data=data
        self.labels=labels

    def __len__(self):

        return len(self.data)

    def __getitem__(self,index):

        x=torch.tensor(self.data[index],dtype=torch.float32)

        y=torch.tensor(self.labels[index],dtype=torch.long)

        return x,y
        