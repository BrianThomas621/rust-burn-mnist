//! Data loading utilities for the MNIST example.
//!
//! This module defines a custom `Batcher` implementation and a batch type used
//! to feed MNIST images and labels to the model. Images are normalized to have
//! mean 0.1307 and standard deviation 0.3081 following the PyTorch MNIST
//! example.
use burn::{
    data::{dataloader::batcher::Batcher, dataset::vision::MnistItem},
    prelude::*,
};

#[derive(Clone, Default)]
/// Batcher that converts raw `MnistItem` samples into tensors on a given device.
///
/// The batcher performs the following preprocessing steps:
/// - Reshapes each image to `[1, 28, 28]` (adds a channel dimension)
/// - Scales pixel values to `[0, 1]`
/// - Normalizes using mean 0.1307 and std 0.3081
///
/// # Example
///
/// ```rust,no_run
/// use burn::backend::Wgpu;
/// use burn::backend::wgpu::WgpuDevice;
/// use burn::data::dataset::vision::MnistDataset;
/// use burn::data::dataloader::batcher::Batcher;
/// use rust_burn_mnist::data::MnistBatcher;
///
/// type MyBackend = Wgpu<f32, i32>;
/// let device = WgpuDevice::default();
/// let item = MnistDataset::test().get(0).unwrap();
/// let batch = MnistBatcher::default().batch::<MyBackend>(vec![item], &device);
/// assert_eq!(batch.images.dims()[0], 1);
/// ```
pub struct MnistBatcher {}

#[derive(Clone, Debug)]
/// A batch of MNIST samples ready to be consumed by the model.
pub struct MnistBatch<B: Backend> {
    /// Image tensor with shape `[batch_size, 28, 28]` and floating point dtype.
    pub images: Tensor<B, 3>,
    /// Target class indices with shape `[batch_size]` and integer dtype.
    pub targets: Tensor<B, 1, Int>,
}

impl<B: Backend> Batcher<B, MnistItem, MnistBatch<B>> for MnistBatcher {
    /// Builds a `MnistBatch` from raw `MnistItem`s and moves it to `device`.
    fn batch(&self, items: Vec<MnistItem>, device: &B::Device) -> MnistBatch<B> {
        let images = items
            .iter()
            .map(|item| TensorData::from(item.image).convert::<B::FloatElem>())
            .map(|data| Tensor::<B, 2>::from_data(data, device))
            .map(|tensor| tensor.reshape([1, 28, 28]))
            // Normalize: scale between [0,1] and make the mean=0 and std=1
            // values mean=0.1307,std=0.3081 are from the PyTorch MNIST example
            // https://github.com/pytorch/examples/blob/54f4572509891883a947411fd7239237dd2a39c3/mnist/main.py#L122
            .map(|tensor| ((tensor / 255) - 0.1307) / 0.3081)
            .collect();

        let targets = items
            .iter()
            .map(|item| {
                Tensor::<B, 1, Int>::from_data([(item.label as i64).elem::<B::IntElem>()], device)
            })
            .collect();

        let images = Tensor::cat(images, 0);
        let targets = Tensor::cat(targets, 0);

        MnistBatch { images, targets }
    }
}
