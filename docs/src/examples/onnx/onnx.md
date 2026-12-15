# ONNX Support

[Open Neural Network Exchange (ONNX)](https://onnx.ai/) support enables seamless
interoperability across different machine learning frameworks and hardware
environments. By providing a standardized, open-source format for representing
models, ONNX eliminates framework lock-in thus allowing teams to train a model
in one environment (such as PyTorch or TensorFlow) and deploy it in another
without rewriting code. It also unlocks cross-platform hardware acceleration and
inference optimizations via runtimes like ONNX Runtime, ensuring faster, more
portable, and production-ready deployments across cloud, edge, and mobile
devices.

## Exporting a model

Support for exporting all inference methods, that are supported, for any of
the generative model architectures implemented within this module is possible
as an extension by loading
[`ONNXExport.jl`](https://github.com/martinkjlarsson/ONNXExport.jl).

We can export a `protocol` with an already trained model, assuming that it
supports all four inference methods, as follows
```julia
using ONNXExport

ONNXExport.save("model.onnx", protocol)
ONNXExport.save("model_encode.onnx", protocol, :encode)
ONNXExport.save("model_decode.onnx", protocol, :decode)
ONNXExport.save("model_categorize.onnx", protocol, :categorize)
```

## Importing a model

Likewise, a *blackbox* model instance `ONNXModel` can be created using ONNX
files as another extension by loading
[`ONNXRunTime.jl`](https://github.com/jw3126/ONNXRunTime.jl).

We can then create a `onnx_protocol` that can be used interchangeably with
`protocol` as follows
```julia
using ONNXRunTime

onnx_model = GenerativeModelProtocols.ONNXModel(;
    eval_path       = "model.onnx",
    encode_path     = "model_encode.onnx",
    decode_path     = "model_decode.onnx",
    categorize_path = "model_categorize.onnx"
)
onnx_protocol = GenerativeModelProtocol(onnx_model)
```

Users are not required to provide all four of these files to load and use an
instance of `ONNXModel`, in case not all four inference methods are needed.