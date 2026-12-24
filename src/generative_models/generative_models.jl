module GenerativeModels

using GenerativeModelProtocols
using DocStringExtensions
using Optimisers
using Lux

using Compat: @compat

import Lux
import Enzyme

macro tabular_denoiser_default_max_period()
    return GenerativeModelProtocols.@tabular_denoiser_default_max_period()
end

macro default_main_group_name()
    return GenerativeModelProtocols.@default_main_group_name()
end

macro default_generative_model_group_name()
    return GenerativeModelProtocols.@default_generative_model_group_name()
end

macro default_tabular_denoiser_group_name()
    return GenerativeModelProtocols.@default_tabular_denoiser_group_name()
end

macro default_print_padding()
    return GenerativeModelProtocols.@default_print_padding()
end

# Generative models
include("diffusion_model.jl")
include("normalizing_flow.jl")
include("gaussian_mixture_model.jl")
include("variational_autoencoder.jl")
include("generative_adversarial_network.jl")

# Exporting
include("onnx_model.jl")

end