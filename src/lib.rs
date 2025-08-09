//! Library entry point for the MNIST example.
//!
//! This crate exposes modules for data handling, model definition, training,
//! and inference. See `main.rs` for a simple end-to-end usage example.
//!
//! # Example
//!
//! Train briefly and run inference with the WGPU backend:
//!
//! ```rust,no_run
//! use burn::backend::{Autodiff, Wgpu};
//! use burn::backend::wgpu::WgpuDevice;
//! use burn::optim::AdamConfig;
//! use burn::data::dataset::vision::MnistDataset;
//! use rust_burn_mnist::model::ModelConfig;
//! use rust_burn_mnist::training::TrainingConfig;
//!
//! type MyBackend = Wgpu<f32, i32>;
//! type MyAutodiffBackend = Autodiff<MyBackend>;
//!
//! let device = WgpuDevice::default();
//! let artifact_dir = "/tmp/guide";
//!
//! // Train (defaults are used for epochs, batch size, etc.)
//! rust_burn_mnist::training::train::<MyAutodiffBackend>(
//!     artifact_dir,
//!     TrainingConfig::new(ModelConfig::new(10, 512), AdamConfig::new()),
//!     device.clone(),
//! );
//!
//! // Inference on a single sample
//! let item = MnistDataset::test().get(0).unwrap();
//! rust_burn_mnist::inference::infer::<MyBackend>(artifact_dir, device.clone(), item);
//! ```
pub mod data;
pub mod model;
pub mod training;
pub mod inference;
