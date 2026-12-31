// Generated from ONNX "models/silero_vad_16k_op15.onnx" by burn-onnx
extern crate alloc;
use burn::prelude::*;
use burn::nn::Linear;
use burn::nn::LinearConfig;
use burn::nn::PaddingConfig1d;
use burn::nn::conv::Conv1d;
use burn::nn::conv::Conv1dConfig;
use burn::tensor::Bytes;
use burn::tensor::TensorData;
use burn_store::BurnpackStore;
use burn_store::ModuleSnapshot;


#[derive(Module, Debug)]
pub struct Model {
    conv1d1: Conv1d,
    constant35: burn::module::Param<Tensor<1>>,
    constant36: burn::module::Param<Tensor<1>>,
    conv1d2: Conv1d,
    conv1d3: Conv1d,
    conv1d4: Conv1d,
    conv1d5: Conv1d,
    linear1: Linear,
    linear2: Linear,
    conv1d6: Conv1d,
    #[module(skip)]
    device: Device,
}


impl Model {
    /// Load model weights from in-memory bytes.
    ///
    /// The bytes must be the contents of a `.bpk` file.
    pub fn from_bytes(bytes: Bytes, device: &Device) -> Self {
        let mut model = Self::new(device);
        let mut store = BurnpackStore::from_bytes(Some(bytes));
        model
            .load_from(&mut store)
            .unwrap_or_else(|e| panic!("Failed to load burnpack bytes: {e}"));
        model
    }
}

impl Model {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let conv1d1 = Conv1dConfig::new(1, 258, 256)
            .with_stride(128)
            .with_padding(PaddingConfig1d::Valid)
            .with_dilation(1)
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let constant35: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([2f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant36: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([2f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let conv1d2 = Conv1dConfig::new(129, 128, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d3 = Conv1dConfig::new(128, 64, 3)
            .with_stride(2)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d4 = Conv1dConfig::new(64, 64, 3)
            .with_stride(2)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d5 = Conv1dConfig::new(64, 128, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let linear1 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear2 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let conv1d6 = Conv1dConfig::new(128, 1, 1)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Valid)
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        Self {
            conv1d1,
            constant35,
            constant36,
            conv1d2,
            conv1d3,
            conv1d4,
            conv1d5,
            linear1,
            linear2,
            conv1d6,
            device: device.clone(),
        }
    }

    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(
        &self,
        input: Tensor<2>,
        state: Tensor<3>,
        sr: i64,
    ) -> (Tensor<2>, Tensor<3>) {
        let constant17_out1: [i64; 2] = [0i64, 64i64];
        let constantofshape1_out1: [i64; 2usize] = [0i64, 0i64];
        let concat1_out1: [i64; 4usize] = [
            &constant17_out1[..],
            &constantofshape1_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape1_out1 = {
            let shape_array = concat1_out1 as [i64; 4usize];
            Tensor::<
                1,
                Int,
            >::from_data(
                TensorData::from(shape_array),
                (&self.device, burn::tensor::DType::I64),
            )
        }
            .reshape([-1, 2]);
        let slice1_out1 = {
            let slice_input = reshape1_out1;
            let slice_dims = slice_input.dims();
            let reverse_bounds = |
                dim: usize,
                start: i64,
                end: i64,
            | -> core::ops::Range<usize> {
                if dim == 0 {
                    return 0..0;
                }
                let dim = dim as i64;
                let start = if start < 0 { start.saturating_add(dim) } else { start };
                let end = if end < 0 { end.saturating_add(dim) } else { end };
                let hi = start.clamp(-1, dim - 1) + 1;
                let lo = (end.clamp(-1, dim - 1) + 1).min(hi);
                (lo as usize)..(hi as usize)
            };
            slice_input
                .slice(
                    s![
                        reverse_bounds(slice_dims[0], - 1i64, - 9223372036854775807i64);
                        - 1, ..
                    ],
                )
        };
        let transpose1_out1 = slice1_out1.permute([1, 0]);
        let reshape2_out1 = transpose1_out1.reshape([-1]);
        let pad1_out1 = input
            .pad(
                {
                    let raw: alloc::vec::Vec<i64> = reshape2_out1
                        .to_data()
                        .convert::<i64>()
                        .try_into_vec::<i64>()
                        .unwrap();
                    assert_eq!(
                        raw.len(), 4usize,
                        "Pad: runtime pads length mismatch (expected {}, got {})",
                        4usize, raw.len(),
                    );
                    [
                        (
                            usize::try_from(raw[0usize])
                                .unwrap_or_else(|_| {
                                    panic!(
                                        "Pad: negative pad value {} at index {}", raw[0usize],
                                        0usize
                                    )
                                }),
                            usize::try_from(raw[2usize])
                                .unwrap_or_else(|_| {
                                    panic!(
                                        "Pad: negative pad value {} at index {}", raw[2usize],
                                        2usize
                                    )
                                }),
                        ),
                        (
                            usize::try_from(raw[1usize])
                                .unwrap_or_else(|_| {
                                    panic!(
                                        "Pad: negative pad value {} at index {}", raw[1usize],
                                        1usize
                                    )
                                }),
                            usize::try_from(raw[3usize])
                                .unwrap_or_else(|_| {
                                    panic!(
                                        "Pad: negative pad value {} at index {}", raw[3usize],
                                        3usize
                                    )
                                }),
                        ),
                    ]
                },
                burn::tensor::ops::PadMode::Reflect,
            );
        let unsqueeze1_out1: Tensor<3> = pad1_out1.unsqueeze_dims::<3>(&[1]);
        let conv1d1_out1 = self.conv1d1.forward(unsqueeze1_out1);
        let slice2_out1 = conv1d1_out1.clone().slice(s![.., 0..129, ..]);
        let slice3_out1 = conv1d1_out1.slice(s![.., 129.., ..]);
        let constant35_out1 = self.constant35.val();
        let pow1_out1 = slice2_out1
            .powf((constant35_out1).unsqueeze_dims(&[0isize, 1isize]));
        let constant36_out1 = self.constant36.val();
        let pow2_out1 = slice3_out1
            .powf((constant36_out1).unsqueeze_dims(&[0isize, 1isize]));
        let add1_out1 = pow1_out1.add(pow2_out1);
        let sqrt1_out1 = add1_out1.sqrt();
        let conv1d2_out1 = self.conv1d2.forward(sqrt1_out1);
        let relu1_out1 = burn::tensor::activation::relu(conv1d2_out1);
        let conv1d3_out1 = self.conv1d3.forward(relu1_out1);
        let relu2_out1 = burn::tensor::activation::relu(conv1d3_out1);
        let conv1d4_out1 = self.conv1d4.forward(relu2_out1);
        let relu3_out1 = burn::tensor::activation::relu(conv1d4_out1);
        let conv1d5_out1 = self.conv1d5.forward(relu3_out1);
        let relu4_out1 = burn::tensor::activation::relu(conv1d5_out1);
        let gather1_out1 = {
            let sliced = relu4_out1.slice(s![.., .., 0]);
            sliced.squeeze_dim::<2usize>(2)
        };
        let gather2_out1 = {
            let sliced = state.clone().slice(s![0, .., ..]);
            sliced.squeeze_dim::<2usize>(0)
        };
        let gather3_out1 = {
            let sliced = state.slice(s![1, .., ..]);
            sliced.squeeze_dim::<2usize>(0)
        };
        let linear1_out1 = self.linear1.forward(gather2_out1);
        let linear2_out1 = self.linear2.forward(gather1_out1);
        let add2_out1 = linear1_out1.add(linear2_out1);
        let split_tensors = add2_out1.split_with_sizes([128, 128, 128, 128].into(), 1);
        let [split1_out1, split1_out2, split1_out3, split1_out4] = split_tensors
            .try_into()
            .unwrap();
        let sigmoid1_out1 = burn::tensor::activation::sigmoid(split1_out1);
        let sigmoid2_out1 = burn::tensor::activation::sigmoid(split1_out2);
        let tanh1_out1 = split1_out3.tanh();
        let sigmoid3_out1 = burn::tensor::activation::sigmoid(split1_out4);
        let mul1_out1 = sigmoid2_out1.mul(gather3_out1);
        let mul2_out1 = sigmoid1_out1.mul(tanh1_out1);
        let add3_out1 = mul1_out1.add(mul2_out1);
        let tanh2_out1 = add3_out1.clone().tanh();
        let mul3_out1 = sigmoid3_out1.mul(tanh2_out1);
        let unsqueeze2_out1: Tensor<3> = mul3_out1.clone().unsqueeze_dims::<3>(&[-1]);
        let unsqueeze3_out1: Tensor<3> = mul3_out1.unsqueeze_dims::<3>(&[0]);
        let unsqueeze4_out1: Tensor<3> = add3_out1.unsqueeze_dims::<3>(&[0]);
        let concat2_out1 = burn::tensor::Tensor::cat(
            [unsqueeze3_out1, unsqueeze4_out1].into(),
            0,
        );
        let relu5_out1 = burn::tensor::activation::relu(unsqueeze2_out1);
        let conv1d6_out1 = self.conv1d6.forward(relu5_out1);
        let sigmoid4_out1 = burn::tensor::activation::sigmoid(conv1d6_out1);
        let squeeze1_out1 = sigmoid4_out1.squeeze_dims::<2>(&[1]);
        let reducemean1_out1 = {
            squeeze1_out1.mean_dim(1usize).squeeze_dims::<1usize>(&[1])
        };
        let unsqueeze5_out1: Tensor<2> = reducemean1_out1.unsqueeze_dims::<2>(&[1]);
        let constant43_out1 = 0i64;
        let mul4_out1 = sr * constant43_out1;
        let cast5_out1 = mul4_out1 as f32;
        let add4_out1 = concat2_out1.add_scalar(cast5_out1);
        (unsqueeze5_out1, add4_out1)
    }
}
