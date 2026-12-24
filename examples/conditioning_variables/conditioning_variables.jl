using Lux, Optimisers
using GenerativeModelProtocols
using Reactant

function make_data(num_samples)
    t = (2.0*π) .* rand(Float64,num_samples)
    d = (2.0*π) .* rand(Float64,num_samples)
    l = 1.0 .+ rand(Float64,num_samples)

    x_noise = (0.05 .* l) .* randn(Float64,num_samples)
    y_noise = (0.05 .* l) .* randn(Float64,num_samples)

    a = cos.(t)
    b = sin.(2.0 .* t)

    cos_d = cos.(d)
    sin_d = sin.(d)

    x = (a .* cos_d - b .* sin_d) .+ x_noise
    y = (a .* sin_d + b .* cos_d) .+ y_noise
    
    return collect(transpose(hcat(l, d, x, y)))
end

function get_protocol(num_samples::Int)
    training_data = make_data(num_samples)
    context_encoder = ContextEncoders.Chain(2, 2)
    # generative_model = GenerativeModels.DiffusionModel(2, 250; conditioning_dim = 2)
    generative_model = GenerativeModels.NormalizingFlow(2; conditioning_dim = 2)

    return GenerativeModelProtocol(generative_model, context_encoder, training_data)
end

protocol = get_protocol(75000)

train!(protocol;
   batchsize = 512,
   epochs    = 3500,
   optimiser = Adam(; eta = 1.0E-3, beta = (0.95,0.999)),
   device    = reactant_device()
)

using Plots
using DifferentialEquations

function make_data(l::AbstractFloat, d::AbstractFloat, n_samples::Int = 75000)
    cond_vars = repeat([l, d], 1, n_samples)
    syn_data = protocol(cond_vars, n_samples)
    
    return histogram2d(
        syn_data[1, :],
        syn_data[2, :];
        bins = 100,
        show_empty_bins=true,
        c = :viridis,
        fillcolor=:viridis,
        aspect_ratio=:equal,
        colorbar=true,
        normalize=:pdf,
        xlims = (-1.5, 1.5),
        ylims = (-1.5, 1.5),
    )
end

make_data(2.0, π/4.0)
