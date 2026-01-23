# ACE - Semantically-Grounded Graph Alignment via Affective Contrastive Learning

This repository contains the implementation of **ACE (Affective Contrastive Embeddings)**, a novel graph-based recommender system that leverages affective information to enhance user-item representations. ACE addresses the challenge of semantic grounding in collaborative filtering by aligning the geometric structure of the user-item interaction graph with emotion-based item similarities, enabling more accurate and semantically meaningful recommendations.

## Table of Contents
- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
- [Running the Code](#running-the-code)
- [Project Structure](#project-structure)
- [Configuration](#configuration)

## Installation

### Prerequisites
- Python 3.12
- Conda, Mamba, or Micromamba

### Environment Setup

1. Create and activate the environment using one of the following options:

**Using Conda:**
```bash
conda env create -f environment.yml
conda activate ACE
```

**Using Mamba:**
```bash
mamba env create -f environment.yml
mamba activate ACE
```

**Using Micromamba:**
```bash
micromamba env create -f environment.yml
micromamba activate ACE
```

## Dataset Setup

Before running the code, you need to place your datasets in the appropriate directory:

1. Navigate to the `datasets/` folder in the project root
2. Place your dataset files in the `datasets/PLACE_DATASETS_HERE` directory
3. Ensure your datasets follow the expected format (see `config/` files)

**Datasets:**
- Amazon Digital Music
- Last.fm
- SiTunes

The datasets are formatted according to the specifications in the configuration files located in the `config/` directory.

## Running the Code

Before running the code, create the proper directories:
```bash
mkdir -p experiment/test/amazon_digital_music/codecarbon_logs
mkdir -p experiment/test/lastfm/codecarbon_logs
mkdir -p experiment/test/situnes/codecarbon_logs
```

The supported execution modes are:
- Training Mode
- Evaluation Mode

### Training Mode
Train a model with specified configuration:
```bash
python -m framework.train -c config/train/*.yml
```

### Evaluation Mode
Evaluate a trained model:
```bash
python -m framework.eval -c config/eval/*.yml
```

## Project Structure

```
ACE/
├── callbacks/            # Framework callbacks
├── config/               # Hyperparameter tuning configurations
│   ├── train/            # Training configurations
│   └── eval/             # Evaluation configurations
├── custom_models/        # Custom model implementations
│   ├── ace/              # ACE model
│   └── baseline/         # Baseline models
├── datasets/             # Dataset storage directory
├── framework/            # Core implementation components
│   ├── data/             # Data processing and loading
│   ├── evaluation/       # Evaluation metrics and tools
│   ├── recommenders/     # Recommender model implementations
│   └── utils/            # Utility functions and helpers
├── environment.yml       # Conda environment specification
└── README.md
```

## Configuration

Configuration files are located in the `config/` directory. Each configuration file defines:
- Model hyperparameters
- Training parameters
- Dataset-specific settings
- Evaluation metrics

To run experiments with different configurations, modify the appropriate YAML file in the `config/` directory or create a new one based on the existing templates.

### Available Configurations:
- `hyperparameter-tuning-amazon_digital_music.yml` - Amazon Digital Music dataset for hyperparameters exploration
- `hyperparameter-tuning-lastfm-emotion-gemini.yml` - Last.fm with emotion features for hyperparameters exploration
- `hyperparameter-tuning-situnes.yml` - SiTunes dataset for hyperparameters exploration
- `*-benchmark.yml` files - Benchmark configurations for each dataset

## Models

### ACE Model
The main ACE model implementation can be found in `custom_models/ace/`.

### Baseline Models
Various baseline models are available in `custom_models/baseline/`:
- AFM
- DCNv2
- EGCF
- FM
- LightCCF
- LightGCL
- SGL
- UltraGCN
- WideDeep
- XSimGCL