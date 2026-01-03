import os
import glob
import torch
import yaml
import pandas as pd
import simple_parsing

from pathlib import Path
from dataclasses import dataclass
from collections import Counter
from torchvision import transforms
from torch.utils.data import DataLoader, random_split, WeightedRandomSampler
from torch.nn import CrossEntropyLoss
from torch.optim import Adam

from utils.models import GalaxyClassifier
from utils.data import GalaxyZooDataset, trim_file_list
from utils import fit


@dataclass
class ClassifierTraining:
    """Arguments for classifier training"""
    run_name: str = "classifier"    # Name of the run


@dataclass
class TrainingConfig:
    epoch_count: int
    batch_size: int
    learning_rate: float
    validation_fraction: float


def load_config(path: Path) -> TrainingConfig:
    # Load training configuration from YAML file
    with open(path) as f:
        raw = yaml.safe_load(f)
        return TrainingConfig(**raw["training"])


def main():
    # Parse CLI arguments
    cli = simple_parsing.parse(ClassifierTraining, dest="options")
    run_dir = Path(f"outputs/{cli.run_name}")
    run_dir.mkdir(parents=True, exist_ok=True)

    default_config = Path("config_default.yaml")
    run_config = run_dir / "config.yaml"

    # Copy default config if not present, and prompt user to edit before each run
    if not run_config.exists():
        print(f"Copying default config to {run_config}")
        run_config.write_text(default_config.read_text())
    input(f"Edit {run_config} as needed, then press ENTER to continue...")

    config = load_config(run_config)

    IMG_DIR = "data/images/images_training_rev1"
    LABEL_PATH = "data/labels.csv"

    # Load labels and match to available images
    labels = pd.read_csv(LABEL_PATH, index_col='GalaxyID')
    img_files = sorted(glob.glob(os.path.join(IMG_DIR, '*.jpg')))
    image_ids = [int(os.path.basename(f).split('.')[0]) for f in img_files]
    labels = labels.loc[labels.index.isin(image_ids)]

    # Select only confident samples and assign class index
    subset = labels[["Class1.1", "Class1.2", "Class1.3"]]
    subset = subset[subset.sum(axis=1) > 0.99]
    subset['label'] = subset.values.argmax(axis=1)

    # Normalize file paths and filter to only those with labels
    img_files = [file.replace('\\', '/') for file in img_files]
    img_files = trim_file_list(img_files, subset)
    labels_tensor = subset['label'].values

    # Define data augmentation for training and deterministic transform for validation
    train_transform = transforms.Compose([
        transforms.CenterCrop(207),
        transforms.Resize((64, 64)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
    ])

    val_transform = transforms.Compose([
        transforms.CenterCrop(207),
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])

    # Use a single dataset object, but swap transform for train/val splits
    dataset = GalaxyZooDataset(img_files, labels_tensor, transform=None)
    train_size = int((1 - config.validation_fraction) * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = val_transform

    # Compute class/sample weights for balanced sampling
    train_labels = [train_dataset[i][1].item() for i in range(len(train_dataset))] # Extract labels from training dataset
    class_sample_count = Counter(train_labels) # Count occurrences of each class
    class_weights = {cls: 1.0 / count for cls, count in class_sample_count.items()} # Inverse frequency
    sample_weights = [class_weights[label] for label in train_labels] # Assign weights to samples
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True) # Resample with replacement

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, sampler=sampler) # Use sampler for training
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size) # Use default sampler for validation

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GalaxyClassifier().to(device)

    # Compute class weights for loss to address class imbalance
    class_counts = Counter(labels_tensor) # Count occurrences of each class
    total = sum(class_counts.values()) # Total number of samples
    loss_weights = torch.tensor([total / (class_counts[i] ** 0.7) for i in range(3)], dtype=torch.float32).to(device) # Adjusted for class imbalance

    criterion = CrossEntropyLoss(weight=loss_weights) # Use weighted loss
    optimizer = Adam(model.parameters(), lr=config.learning_rate) # Use Adam optimizer

    summary = fit(model, optimizer, criterion, train_loader, val_loader, config.epoch_count)

    torch.save(model.state_dict(), run_dir / "classifier.pt")
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)
    summary.save_plot(run_dir / "plots" / "training_summary.pdf")

    with open(run_dir / "history.yaml", "w") as f:
        yaml.dump({"loss": summary.training_losses}, f)


if __name__ == "__main__":
    main()
