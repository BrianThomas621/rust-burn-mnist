//! Binary entry point that trains a simple CNN on MNIST and performs a quick
//! inference demo.
//!
//! The backend is selected based on the `cuda` feature:
//! - Without `cuda`, it uses the WGPU backend
//! - With `cuda`, it uses the CUDA backend
use burn::backend::Autodiff;
#[cfg(not(feature = "cuda"))]
use burn::backend::Wgpu;
#[cfg(feature = "cuda")]
use burn::backend::cuda::{Cuda, CudaDevice};
#[cfg(not(feature = "cuda"))]
use burn::backend::wgpu::WgpuDevice;
use burn::optim::AdamConfig;
use burn::data::dataset::Dataset;
use rust_burn_mnist::{model::ModelConfig, training::TrainingConfig};

/// Trains the model and runs inference on a single test sample.
fn main() {
    #[cfg(feature = "cuda")]
    {
        type MyBackend = Cuda<f32, i32>;
        type MyAutodiffBackend = Autodiff<MyBackend>;
        let device = CudaDevice::new(0);
        eprintln!("Using CUDA device 0");
        let artifact_dir = "/tmp/guide";
        rust_burn_mnist::training::train::<MyAutodiffBackend>(
            artifact_dir,
            TrainingConfig::new(ModelConfig::new(10, 512), AdamConfig::new()),
            device.clone(),
        );

        // Quick inference demo on a sample from the MNIST test set
        let item = burn::data::dataset::vision::MnistDataset::test()
            .get(42)
            .expect("Test sample should be available");
        rust_burn_mnist::inference::infer::<MyBackend>(artifact_dir, device.clone(), item);
    }

    #[cfg(not(feature = "cuda"))]
    {
        type MyBackend = Wgpu<f32, i32>;
        type MyAutodiffBackend = Autodiff<MyBackend>;

        let device = WgpuDevice::default();
        let artifact_dir = "/tmp/guide";
        rust_burn_mnist::training::train::<MyAutodiffBackend>(
            artifact_dir,
            TrainingConfig::new(ModelConfig::new(10, 512), AdamConfig::new()),
            device.clone(),
        );

        // Quick inference demo on a sample from the MNIST test set
        let item = burn::data::dataset::vision::MnistDataset::test()
            .get(42)
            .expect("Test sample should be available");
        rust_burn_mnist::inference::infer::<MyBackend>(artifact_dir, device.clone(), item);
    }
}
