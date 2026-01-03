## Overview

This personal project was completed during my time at the University of Geneva 2025 (Feb - June)
under a Masters/Bachelors course (Physics Applications of AI).

This file, `README.md`, provides instructions to run my models and evaluations for the Galaxy Zoo Project. To reproduce the same results provided in my report, we will be using `outputs/baseline/classifier.pt` as the pre-trained classifier to ensure consistency with the report's results. You may tweak the hyperparameters (see `config_default.yaml`) or use another pre-trained classifier to provide a result that is different from the report. All functions will be accompanied with comments on its purpose. Single line comments will also be present throughout the project to explain certain parts of the code. Please read carefully to ensure you can reproduce results and understand the workflow.

### Installation

**I would recommend creating a virtual environment before dependencies installation.**
```sh
python -m venv venv
```
Make sure to activate the virtual environment within your terminal.

**Install dependencies**
```sh
pip install -r requirements.txt
```
Make sure you are in root before running the command. This will install all required packages in your virtual environment.

**Download Data**
```sh
./setup.sh
```
This will download the necessary image data required. You do not have to manually move any files.

### Data Folder

- All training and evaluation images data be found in `data/images/images_training_rev1/`
- Label CSV can be found in `data/labels.csv`. 
- Probability distributions for the classifications for each of the training images can be found in `data/training_solutions_rev1.csv`.

### Utils Folder

- `__init__.py`: Contains core training utilities, including the main training loop (`fit`), epoch summary tracking (`TrainingSummary`), loss/accuracy computation, and helper functions for model evaluation and plotting.
- `data.py`: Provides the `GalaxyZooDataset` class for loading image and label data, and a helper function `trim_file_list` to match image files with available labels.
- `losses.py`: Implements custom loss functions, such as `constrained_mse_loss`, for regression tasks with domain-specific constraints.
- `models.py`: Defines the neural network architectures for both classification (`GalaxyClassifier`) and regression (`GalaxyRegressor`), including multi-head outputs and integration with classifier predictions for guided regression.

### Outputs Folder

- A default `baseline` pre-trained classifier model should be included.
- All new runs will be created within this folder.

### Configuration

- All training and evaluation scripts use a YAML config file for hyperparameters (see `config_default.yaml`).
- When you run a script with a new `--run_name`, the default config is copied to `outputs/<run_name>/config.yaml`. Edit this file to change settings for that run.

### Training

#### Steps
- Train a classifier with a run name of choice (`baseline` has been provided as a default in this project to replicate report results). (For Exercise 1)
- Evaluate the classifier based on the run name.
- Train a regressor with a run name of choice and choose a pre-trained classifier as its guide. (For Exercise 2 & 3)
- Evaluate the regressor based on the run name.

#### Classification
To train the classifier:
```sh
python train_classifier.py --run_name <run_name>
```
- Options:
  - `--run_name`: Name for the output directory (default: `classifier`).

- A training summary report is available after the run for viewing under the run's `plots/` directory named `training_summary.pdf`.

#### Regression
To train the regressor:
```sh
python train_regressor_with_classifier.py --run_name <run_name> --classifier_path_name <classifier_run_name>
```
- Options:
  - `--run_name`: Name for the output directory (default: `regressor_with_classifier`).
  - `--classifier_path_name` Should point to a trained classifier in the outputs directory
  (to achieve the same results as the report, use current default: `baseline`).

- A training summary report is available after the run for viewing under the run's `plots/` directory named `training_summary.pdf`.

### Evaluation

#### Classifier Evaluation
```sh
python evaluate_classifier.py --run_name <classifier_run_name>
```
- Prints a classification report for the trained classifier in the cli.

#### Regression Evaluation
```sh
python evaluate_regressor.py --run_name <regressor_run_name> --classifier_path_name <classifier_run_name>
```
- Prints MSE for each regression target in the cli and saves scatter plots to the run's `plots/` directory named `regression_scatter_full.pdf`.

### Output Structure
Each run creates an output directory under `outputs/<run_name>/` containing:
- `config.yaml`: The config used for this run.
- `classifier.pt` or `regressor.pt`: Model weights.
- `history.yaml`: Training loss history.
- `plots/`: Training curves and evaluation plots.

### Customization to project
- You can add new models, losses, or data processing steps by editing the files in the `utils/` directory.

### Notes
- All scripts support command-line arguments via `simple_parsing`.
- For reproducibility, always use the same `run_name` for training and evaluation.
- For more details on each script, use the `--help` flag, e.g.:
  ```sh
  python train_classifier.py --help
  ```

---

If you have questions or issues, please refer to the code comments or email me at nigel.koh@etu.unige.ch