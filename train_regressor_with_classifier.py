import glob
import torch
import yaml
import pandas as pd
import simple_parsing

from pathlib import Path
from dataclasses import dataclass
from torchvision import transforms
from torch.utils.data import DataLoader, random_split
from torch.optim import Adam
from PIL import Image

from utils.models import GalaxyClassifier, GalaxyRegressor
from utils.losses import constrained_mse_loss
from utils import TrainingSummary


@dataclass
class RegressorTraining:
    """Arguments for regression training."""
    run_name: str = "regressor_with_classifier"     # Name of the run
    classifier_path_name: str = "baseline"          # Path to the classifier model to load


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
    cli = simple_parsing.parse(RegressorTraining, dest="options")
    run_dir = Path(f"outputs/{cli.run_name}")
    run_dir.mkdir(parents=True, exist_ok=True)

    default_config = Path("config_default.yaml")
    run_config = run_dir / "config.yaml"
    # Copy default config if not present, and prompt user to edit
    if not run_config.exists():
        run_config.write_text(default_config.read_text())
    input(f"Edit {run_config} as needed, then press ENTER to continue...")

    config = load_config(run_config)

    IMG_DIR = "data/images/images_training_rev1"
    LABEL_PATH = "data/labels.csv"
    # Load labels and match to available images
    labels = pd.read_csv(LABEL_PATH, index_col="GalaxyID")
    img_files = sorted(glob.glob(f"{IMG_DIR}/*.jpg"))
    image_ids = [int(Path(f).stem) for f in img_files]
    labels = labels.loc[labels.index.isin(image_ids)]

    # Select regression and constraint columns, filter to valid samples
    target_cols = [
        "Class2.1", "Class2.2",                                                             # Q2
        "Class7.1", "Class7.2", "Class7.3",                                                 # Q7
        "Class6.1", "Class6.2",                                                             # Q6 (oddity yes/no)
        "Class8.1", "Class8.2", "Class8.3", "Class8.4", "Class8.5", "Class8.6", "Class8.7"  # Q8 (odd features)
    ]
    constraint_cols = ["Class1.1", "Class1.2"]
    subset = labels[target_cols + constraint_cols]
    subset = subset[subset.sum(axis=1) > 0]
    img_files = [f.replace('\\', '/') for f in img_files]
    img_files = [f for f in img_files if int(Path(f).stem) in subset.index]

    targets = subset[target_cols].values.astype("float32")
    q1_1 = subset["Class1.1"].values.astype("float32")
    q1_2 = subset["Class1.2"].values.astype("float32")

    # Define image transform
    transform = transforms.Compose([
        transforms.CenterCrop(207),
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])

    # Custom dataset that returns classifier predictions as additional input
    class ClassifierGuidedDataset(torch.utils.data.Dataset):
        def __init__(self, paths, targets, q1_1, q1_2, transform, classifier):
            self.paths = paths
            self.targets = targets
            self.q1_1 = q1_1
            self.q1_2 = q1_2
            self.transform = transform
            self.classifier = classifier

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, idx):
            image = Image.open(self.paths[idx]).convert("RGB")
            image_tensor = self.transform(image)
            label = torch.from_numpy(self.targets[idx])
            q1_1_val = torch.tensor(self.q1_1[idx], dtype=torch.float32)
            q1_2_val = torch.tensor(self.q1_2[idx], dtype=torch.float32)

            # Generate classifier prediction (probabilities) for this image
            with torch.no_grad():
                self.classifier.eval()
                logits = self.classifier(image_tensor.unsqueeze(0).to(next(self.classifier.parameters()).device))
                probs = torch.softmax(logits, dim=1).squeeze(0).cpu()

            return image_tensor, probs, label, q1_1_val, q1_2_val

    # Load pretrained classifier
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classifier = GalaxyClassifier().to(device)
    classifier.load_state_dict(torch.load("outputs/" + cli.classifier_path_name + "/classifier.pt", map_location=device))
    classifier.eval()

    # Create dataset and split into train/val
    dataset = ClassifierGuidedDataset(
        img_files, targets, q1_1, q1_2, transform, classifier)
    train_size = int((1 - config.validation_fraction) * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True) # Shuffle for training
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size) # No shuffle for validation

    # Setup regressor, optimizer, and training summary
    regressor = GalaxyRegressor().to(device)
    optimizer = Adam(regressor.parameters(), lr=config.learning_rate)
    summary = TrainingSummary(printing_interval_epochs=1)

    # Training loop
    for epoch in range(config.epoch_count):
        regressor.train()
        train_loss = 0.0
        for images, class_probs, targets, q1_1_vals, q1_2_vals in train_loader:
            images = images.to(device)
            class_probs = class_probs.to(device)
            targets = targets.to(device)
            q1_1_vals = q1_1_vals.to(device)
            q1_2_vals = q1_2_vals.to(device)

            optimizer.zero_grad() # Zero gradients before each batch
            preds = regressor(images, class_probs) # Forward pass

            # Compute loss with constraints
            # alpha is set to 1.0 for constraints
            # 1.0 provides the best result (have tested up to 5.0 and it does not improve the results)
            loss = constrained_mse_loss(preds, targets, q1_1_vals, q1_2_vals, alpha=1.0)

            loss.backward() # Backward pass
            optimizer.step() # Backpropagation

            train_loss += loss.item()
        train_loss /= len(train_loader) 
        regressor.eval()
        val_loss = 0.0
        with torch.no_grad(): # No gradients for validation
            for images, class_probs, targets, q1_1_vals, q1_2_vals in val_loader:
                images = images.to(device)
                class_probs = class_probs.to(device)
                targets = targets.to(device)
                q1_1_vals = q1_1_vals.to(device)
                q1_2_vals = q1_2_vals.to(device)
                preds = regressor(images, class_probs)

                # Compute validation loss with constraints
                loss = constrained_mse_loss(
                    preds, targets, q1_1_vals, q1_2_vals, alpha=1.0)
                val_loss += loss.item()
        val_loss /= len(val_loader)

        # Log losses (but accuracy is not meaningful for regression therefore 0.0)
        summary.append_epoch_summary(train_loss, 0.0, val_loss, 0.0)

    # Save model and training summary
    torch.save(regressor.state_dict(), run_dir / "regressor.pt")
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)
    summary.save_plot(run_dir / "plots" / "training_summary.pdf")
    with open(run_dir / "history.yaml", "w") as f:
        yaml.dump({"loss": summary.training_losses}, f)


if __name__ == "__main__":
    main()