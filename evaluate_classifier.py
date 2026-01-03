import glob
import torch
import pandas as pd
import simple_parsing

from pathlib import Path
from dataclasses import dataclass
from sklearn.metrics import classification_report
from torchvision import transforms
from torch.utils.data import DataLoader

from utils.models import GalaxyClassifier
from utils.data import GalaxyZooDataset, trim_file_list


@dataclass
class ClassifierEvaluation:
    """Arguments for classifier evaluation."""
    run_name: str = "baseline"  # Name of the run


def main():
    # Parse CLI arguments
    cli = simple_parsing.parse(ClassifierEvaluation, dest="options")
    run_dir = Path(f"outputs/{cli.run_name}")

    IMG_DIR = "data/images/images_training_rev1"
    LABEL_PATH = "data/labels.csv"

    # Load labels and match to available images
    labels = pd.read_csv(LABEL_PATH, index_col="GalaxyID")
    img_files = sorted(glob.glob(f"{IMG_DIR}/*.jpg"))
    image_ids = [int(Path(f).stem) for f in img_files]
    labels = labels.loc[labels.index.isin(image_ids)]

    # Select confident samples and assign class index
    subset = labels[["Class1.1", "Class1.2", "Class1.3"]]
    subset = subset[subset.sum(axis=1) > 0.99]
    subset["label"] = subset.values.argmax(axis=1)

    # Normalize file paths and filter to only those with labels
    img_files = [file.replace('\\', '/') for file in img_files]
    img_files = trim_file_list(img_files, subset)
    labels_tensor = subset["label"].values

    # Define deterministic transform for evaluation
    val_transform = transforms.Compose([
        transforms.CenterCrop(207),
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])

    # Create dataset and dataloader
    dataset = GalaxyZooDataset(img_files, labels_tensor, transform=val_transform)
    val_loader = DataLoader(dataset, batch_size=64) # Adjust batch size as needed

    # Load trained classifier
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GalaxyClassifier().to(device)
    model.load_state_dict(torch.load(run_dir / "classifier.pt", map_location=device))
    model.eval()

    all_preds, all_labels = [], []

    # Run inference and collect predictions
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy() # Get predicted class indices
            all_preds.extend(preds) # Store predictions
            all_labels.extend(labels.numpy()) # Store true labels

    # Print classification report
    print(classification_report(all_labels, all_preds, target_names=["Smooth", "Disk", "Flawed"]))


if __name__ == "__main__":
    main()
