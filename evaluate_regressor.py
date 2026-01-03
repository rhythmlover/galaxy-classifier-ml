import numpy as np
import glob
import torch
import pandas as pd
import simple_parsing
import matplotlib.pyplot as plt

from pathlib import Path
from dataclasses import dataclass
from sklearn.metrics import mean_squared_error
from torchvision import transforms
from PIL import Image

from utils.models import GalaxyClassifier, GalaxyRegressor


@dataclass
class RegressorEvaluation:
    """Arguments for regression evaluation."""
    run_name: str = "regressor_with_classifier"     # Name of the run
    classifier_path_name: str = "baseline"          # Path to the classifier model to load


def main():
    # Parse CLI arguments
    cli = simple_parsing.parse(RegressorEvaluation, dest="options")
    run_dir = Path(f"outputs/{cli.run_name}")
    
    IMG_DIR = "data/images/images_training_rev1"
    LABEL_PATH = "data/labels.csv"
    
    # Define all columns to use (regression targets and constraints)
    all_cols = [
        "Class2.1", "Class2.2",                                                                 # Q2
        "Class7.1", "Class7.2", "Class7.3",                                                     # Q7
        "Class6.1", "Class6.2",                                                                 # Q6
        "Class8.1", "Class8.2", "Class8.3", "Class8.4", "Class8.5", "Class8.6", "Class8.7",     # Q8
        "Class1.1", "Class1.2"                                                                  # For constraints
    ]

    # Load labels and match to available images
    labels = pd.read_csv(LABEL_PATH, index_col="GalaxyID")
    img_files = sorted(glob.glob(f"{IMG_DIR}/*.jpg"))
    image_ids = [int(Path(f).stem) for f in img_files]
    labels = labels.loc[labels.index.isin(image_ids)]
    labels = labels[all_cols]
    labels = labels[labels.sum(axis=1) > 0]

    # Normalize file paths and filter to only those with labels
    img_files = [f.replace('\\', '/') for f in img_files]
    img_files = [f for f in img_files if int(Path(f).stem) in labels.index]
    targets = labels.iloc[:, :14].values.astype("float32")
    q1_1 = labels["Class1.1"].values.astype("float32")
    q1_2 = labels["Class1.2"].values.astype("float32")

    # Define deterministic transform for evaluation
    transform = transforms.Compose([
        transforms.CenterCrop(207),
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])

    # Load trained classifier and regressor
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classifier = GalaxyClassifier().to(device)
    classifier.load_state_dict(torch.load("outputs/" + cli.classifier_path_name + "/classifier.pt", map_location=device))
    classifier.eval()

    model = GalaxyRegressor().to(device)
    model.load_state_dict(torch.load(run_dir / "regressor.pt", map_location=device))
    model.eval()

    preds, truths = [], []

    # Run inference for each image
    for i, img_path in enumerate(img_files):
        image = Image.open(img_path).convert("RGB") # Open image and convert to RGB
        tensor_img = transform(image).unsqueeze(0).to(device) # Apply transform and add batch dimension

        with torch.no_grad(): # Get classifier predictions
            logits = classifier(tensor_img) # Forward pass through classifier
            probs = torch.softmax(logits, dim=1) # Get probabilities
            output = model(tensor_img, probs).cpu().numpy().squeeze() # Forward pass through regressor
            truth = targets[i] # Get the corresponding target

        preds.append(output) # Store predictions
        truths.append(truth) # Store ground truth

    preds = np.array(preds)
    truths = np.array(truths)
    mse = mean_squared_error(truths, preds, multioutput="raw_values")

    col_names = all_cols[:14]
    print("Mean Squared Errors:")
    for i, col in enumerate(col_names):
        print(f"{col} MSE: {mse[i]:.5f}")
    print(f"Overall Mean MSE: {mse.mean():.5f}")

    # Constraint MSEs (sum of Q2 and Q7 groups vs Q1 targets)
    pred_q2_sum = preds[:, 0] + preds[:, 1]
    pred_q7_sum = preds[:, 2] + preds[:, 3] + preds[:, 4]
    q2_constraint_mse = mean_squared_error(pred_q2_sum, q1_2)
    q7_constraint_mse = mean_squared_error(pred_q7_sum, q1_1)
    print(f"Q2 group sum vs Class1.2 MSE: {q2_constraint_mse:.5f}")
    print(f"Q7 group sum vs Class1.1 MSE: {q7_constraint_mse:.5f}")

    # Scatter plots for each regression target
    plot_dir = run_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(2, 7, figsize=(20, 6))
    axs = axs.flatten()
    for i, col in enumerate(col_names):
        axs[i].scatter(truths[:, i], preds[:, i], alpha=0.3, s=5)
        axs[i].plot([0, 1], [0, 1], color='red', linestyle='--')
        axs[i].set_title(col)
        axs[i].set_xlim(0, 1)
        axs[i].set_ylim(0, 1)
        axs[i].set_xlabel("True")
        axs[i].set_ylabel("Predicted")
    plt.tight_layout()
    plt.savefig(plot_dir / "regression_scatter_full.pdf")
    plt.close()

if __name__ == "__main__":
    main()
