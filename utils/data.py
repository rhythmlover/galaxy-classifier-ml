import torch
from PIL import Image
from torch.utils.data import Dataset

class GalaxyZooDataset(Dataset):
    def __init__(self, file_list, labels, transform=None):
        self.file_list = file_list
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        img_path = self.file_list[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = self.labels[idx]
        return image, torch.tensor(label)

# Function to trim the file list based on the labels DataFrame
def trim_file_list(files, labels_df):
    return [file for file in files if int(file.split("/")[-1].split(".")[0]) in labels_df.index]