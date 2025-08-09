//! Training utilities for fitting the MNIST model and saving artifacts.
//!
//! Exposes a `TrainingConfig` for hyperparameters and a `train` function that
//! configures data loaders, metrics, a learner, and persists the trained model
//! and configuration to disk.
use crate::data::{MnistBatch, MnistBatcher};
use crate::model::{Model, ModelConfig};
use burn::data::dataloader::DataLoaderBuilder;
use burn::data::dataset::vision::MnistDataset;
use burn::module::Module;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::AdamConfig;
use burn::prelude::{Config, Int, Tensor};
use burn::record::CompactRecorder;
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::train::metric::{AccuracyMetric, LossMetric};
use burn::train::{ClassificationOutput, LearnerBuilder, TrainOutput, TrainStep, ValidStep};

impl<B: Backend> Model<B> {
    /// Forward pass specialized for classification with cross-entropy loss.
    pub fn forward_classification(
        &self,
        images: Tensor<B, 3>,
        targets: Tensor<B, 1, Int>,
    ) -> ClassificationOutput<B> {
        let output = self.forward(images);
        let loss = CrossEntropyLossConfig::new()
            .init(&output.device())
            .forward(output.clone(), targets.clone());

        ClassificationOutput::new(loss, output, targets)
    }
}

impl<B: AutodiffBackend> TrainStep<MnistBatch<B>, ClassificationOutput<B>> for Model<B> {
    /// One training step: compute loss, backpropagate and return gradients.
    fn step(&self, batch: MnistBatch<B>) -> TrainOutput<ClassificationOutput<B>> {
        let item = self.forward_classification(batch.images, batch.targets);

        TrainOutput::new(self, item.loss.backward(), item)
    }
}

impl<B: Backend> ValidStep<MnistBatch<B>, ClassificationOutput<B>> for Model<B> {
    /// One validation step: compute loss and metrics, no gradients.
    fn step(&self, batch: MnistBatch<B>) -> ClassificationOutput<B> {
        self.forward_classification(batch.images, batch.targets)
    }
}

#[derive(Config)]
/// Hyperparameters and settings controlling the training run.
///
/// # Example
///
/// ```rust,no_run
/// use burn::backend::{Autodiff, Wgpu};
/// use burn::backend::wgpu::WgpuDevice;
/// use burn::optim::AdamConfig;
/// use rust_burn_mnist::model::ModelConfig;
/// use rust_burn_mnist::training::{train, TrainingConfig};
///
/// type MyBackend = Wgpu<f32, i32>;
/// type MyAutodiffBackend = Autodiff<MyBackend>;
/// let device = WgpuDevice::default();
/// let artifact_dir = "/tmp/guide";
///
/// let config = TrainingConfig::new(ModelConfig::new(10, 512), AdamConfig::new());
/// train::<MyAutodiffBackend>(artifact_dir, config, device);
/// ```
pub struct TrainingConfig {
    pub model: ModelConfig,
    pub optimizer: AdamConfig,
    #[config(default = 10)]
    pub num_epochs: usize,
    #[config(default = 64)]
    pub batch_size: usize,
    #[config(default = 4)]
    pub num_workers: usize,
    #[config(default = 42)]
    pub seed: u64,
    #[config(default = 1.0e-4)]
    pub learning_rate: f64,
}

fn create_artifact_dir(artifact_dir: &str) {
    // Remove existing artifacts before to get an accurate learner summary
    std::fs::remove_dir_all(artifact_dir).ok();
    std::fs::create_dir_all(artifact_dir).ok();
}

/// Trains the model using the provided `config` and `device`, saving artifacts
/// under `artifact_dir`.
///
/// Artifacts include:
/// - `config.json`: serialized `TrainingConfig`
/// - `model`: trained weights recorded with a compact recorder
///
/// # Example
///
/// See the `TrainingConfig` example above for an end-to-end training snippet.
pub fn train<B: AutodiffBackend>(artifact_dir: &str, config: TrainingConfig, device: B::Device) {
    create_artifact_dir(artifact_dir);
    config
        .save(format!("{artifact_dir}/config.json"))
        .expect("Config should be saved successfully");

    B::seed(config.seed);

    let batcher = MnistBatcher::default();

    let dataloader_train = DataLoaderBuilder::new(batcher.clone())
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .build(MnistDataset::train());

    let dataloader_test = DataLoaderBuilder::new(batcher)
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .build(MnistDataset::test());

    let learner = LearnerBuilder::new(artifact_dir)
        .metric_train_numeric(AccuracyMetric::new())
        .metric_valid_numeric(AccuracyMetric::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_file_checkpointer(CompactRecorder::new())
        .devices(vec![device.clone()])
        .num_epochs(config.num_epochs)
        .summary()
        .build(
            config.model.init::<B>(&device),
            config.optimizer.init(),
            config.learning_rate,
        );

    let model_trained = learner.fit(dataloader_train, dataloader_test);

    model_trained
        .save_file(format!("{artifact_dir}/model"), &CompactRecorder::new())
        .expect("Trained model should be saved successfully");
}
