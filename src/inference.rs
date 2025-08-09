//! Inference utilities for running predictions with a trained model.
//!
//! This module loads the saved model artifacts and runs a forward pass on a
//! single `MnistItem`, printing both the predicted and expected labels.
use crate::data::MnistBatcher;
use crate::training::TrainingConfig;
use burn::data::dataset::vision::MnistItem;
use burn::record::CompactRecorder;
use burn::tensor::backend::Backend;
use burn::config::Config;
use burn::module::Module;
use burn::record::Recorder;
use burn::data::dataloader::batcher::Batcher;

/// Runs inference on a single MNIST sample using artifacts found at
/// `artifact_dir`.
///
/// Expects `config.json` and `model` files produced by training. The model is
/// built using the configuration, its weights are loaded, and a prediction is
/// performed on the provided `item`.
///
/// # Example
///
/// ```rust,no_run
/// use burn::backend::Wgpu;
/// use burn::backend::wgpu::WgpuDevice;
/// use burn::data::dataset::vision::MnistDataset;
/// use rust_burn_mnist::inference::infer;
///
/// type MyBackend = Wgpu<f32, i32>;
/// let device = WgpuDevice::default();
/// let item = MnistDataset::test().get(0).unwrap();
/// infer::<MyBackend>("/tmp/guide", device, item);
/// ```
pub fn infer<B: Backend>(artifact_dir: &str, device: B::Device, item: MnistItem) {
    let config = TrainingConfig::load(format!("{artifact_dir}/config.json"))
        .expect("Config should exist for the model; run train first");
    let record = CompactRecorder::new()
        .load(format!("{artifact_dir}/model").into(), &device)
        .expect("Trained model should exist; run train first");

    let model = config.model.init::<B>(&device).load_record(record);

    let label = item.label;
    let batcher = MnistBatcher::default();
    let batch = batcher.batch(vec![item], &device);
    let output = model.forward(batch.images);
    let predicted = output.argmax(1).flatten::<1>(0, 1).into_scalar();

    println!("Predicted {predicted} Expected {label}");
}