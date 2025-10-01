# Neural Network Training and Hyperparameter Optimization

This repository provides a flexible framework for training neural network models with automated hyperparameter optimization using Optuna. The system supports both 3D U-Net and Graph Neural Network (GNN) architectures.

## Installation

```bash
# Install core dependencies
pip install torch torchvision optuna numpy

# For Graph Neural Network models (optional)
pip install torch-geometric
```
## Key Features

- **Configurable Training**: JSON-based configuration for model, training, and data loader settings
- **Hyperparameter Optimization**: Automated hyperparameter search using Optuna with customizable search spaces
- **Flexible Architecture**: Supports multiple model types (UNet, GraphGNN) and data loaders
- **Training Monitoring**: Logs training progress, saves model checkpoints, and implements early stopping

## Quick Start

1. Configure your experiment in a JSON config file (see `config_example/`)
2. Use `test.py` to validate your configuration
3. Run `test_train.py` to start hyperparameter optimization and training

The framework automatically handles device management (CPU/GPU), model saving, and performance tracking.