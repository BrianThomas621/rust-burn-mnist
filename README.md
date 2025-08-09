# MNIST Classifier Built with Rust and Burn

A minimal MNIST classifier built with Burn, an emerging deep learning framework for Rust. It demonstrates a small convolutional neural network, a data pipeline, training/validation loops, metrics, and artifact recording using Burn’s training APIs. 

- Burn: An ergonomic, backend-agnostic DL framework for Rust focused on performance, modularity, and portability. It supports dynamic and compiled backends, autodiff, training utilities, and datasets.

Key files:
- [Cargo.toml](Cargo.toml)
- [src/lib.rs](src/lib.rs)
- [src/main.rs](src/main.rs)
- [src/model.rs](src/model.rs)
- [src/data.rs](src/data.rs)
- [src/training.rs](src/training.rs)

## Project structure

```text
.
├── .gitignore
├── Cargo.lock
├── Cargo.toml
├── README.md
└── src/
```

- src/: Library and binary crate sources. Includes the CNN model (in `model.rs`), MNIST batcher (in `data.rs`), training loop and metrics (in `training.rs`), and entry point (in `main.rs`).
- Artifacts: Training writes model and config artifacts to a directory specified at runtime (see `artifact_dir` in [src/main.rs](src/main.rs)); paths are created on demand and are not committed.

## Usage

To train the model with a CUDA backend: 

```bash
cargo run --release --features cuda
```
- Requires a working NVIDIA CUDA toolkit/driver installation. If a CUDA device is not available at runtime, the app falls back to WGPU automatically.

- Running without the `cuda` feature uses WGPU by default:

```bash
cargo run --release
```

- On first run, the MNIST dataset is downloaded automatically.
- Artifacts (config and trained weights) are saved under the `artifact_dir` set in [src/main.rs](src/main.rs).


## What this example shows

- **CNN for classification**:
  - 2D convolutions, adaptive average pooling, ReLU activations, linear layers, dropout (see [src/model.rs](src/model.rs)).
- **Separation of concerns**:
  - Data batching and normalization for MNIST (see [src/data.rs](src/data.rs)).
  - Training configuration, metrics, checkpointing, and fit loop (see [src/training.rs](src/training.rs)).
  - Thin entry that wires backend, optimizer, and config (see [src/main.rs](src/main.rs)).
- **Strong typing across tensors and devices**:
  - Static typing over backend (`Backend` / `AutodiffBackend`) and tensor ranks/types.
- **Modular configuration**:
  - `#[derive(Config)]` for model and training configs; persist/restore via JSON.
- **Device-agnostic execution**:
  - WGPU compute backend selection with one-line device instantiation.

## Notable techniques used

- **Autodiff over a hardware backend**:
  - `Autodiff<Wgpu<f32, i32>>` for gradient tracking while executing on WGPU.
- **Batched data pipeline**:
  - `DataLoaderBuilder` with shuffling, worker count, and seed control for determinism.
- **Classification training task**:
  - Cross-entropy loss, accuracy and loss metrics, and a high-level `LearnerBuilder` for orchestration.
- **Artifact management**:
  - `CompactRecorder` for saving model weights; JSON export of run configuration for reproducibility.
- **Controlled initialization**:
  - Layer-by-layer `*_Config::new(...).init(device)` for explicit shapes and device binding.

## Technologies and libraries

- **Burn**
  - [Website](https://burn.dev)
  - [Docs (latest)](https://docs.rs/burn/latest/burn/)
  - [Crate](https://crates.io/crates/burn)
- **WGPU backend (compute)**
  - [Project](https://github.com/gfx-rs/wgpu)
  - Burn feature: `wgpu`
- **Autodiff engine**
  - [Burn autodiff](https://docs.rs/burn/latest/burn/tensor/autodiff/index.html)
- **Datasets and dataloaders**
  - [Vision datasets (MNIST)](https://docs.rs/burn/latest/burn/data/dataset/vision/index.html)
  - [Dataloader](https://docs.rs/burn/latest/burn/data/dataloader/index.html)
- **Optimizer**
  - [Adam](https://docs.rs/burn/latest/burn/optim/struct.AdamConfig.html)
- **Metrics and training**
  - [Metrics](https://docs.rs/burn/latest/burn/train/metric/index.html)
  - [Learner](https://docs.rs/burn/latest/burn/train/struct.LearnerBuilder.html)

No custom fonts are used in this project.

## How it works (at a glance)

- [src/model.rs](src/model.rs): Defines `Model<B>` and `ModelConfig` for a small CNN with dropout and ReLU. `init` wires layer configs to a `device`.
- [src/data.rs](src/data.rs): Batcher normalizes MNIST images and assembles `(images, targets)` tensors per batch.
- [src/training.rs](src/training.rs): `TrainingConfig` and `train` function orchestrate dataloaders, metrics, learner, and checkpointing.
- [src/main.rs](src/main.rs): Selects `Wgpu<f32, i32>` backend, wraps with `Autodiff`, sets `artifact_dir`, and calls `train`.


## Further Resources:

- [Burn Project Homepage](https://burn.dev)
- [MNIST Viewer](https://observablehq.com/@davidalber/mnist-viewer)

(Note: Make sure to select the Test Data set during inference to make sure you get the correct label! i.e. index 42 is labeled "4" in the Test dataset.)