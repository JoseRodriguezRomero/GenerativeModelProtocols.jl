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

function make_data(l, d, num_samples)
    t = (2.0*π) .* rand(Float64,num_samples)
    x_noise = (0.05 * l) .* randn(Float64,num_samples)
    y_noise = (0.05 * l) .* randn(Float64,num_samples)

    a = cos.(t)
    b = sin.(2.0 .* t)

    cos_d = cos(d)
    sin_d = sin(d)

    x = (a .* cos_d - b .* sin_d) .+ x_noise
    y = (a .* sin_d + b .* cos_d) .+ y_noise
    
    return collect(transpose(hcat(x, y)))
end

function get_protocol(num_samples::Int)
    training_data = make_data(num_samples)
    context_encoder = ContextEncoders.Chain(2, 2)
    # generative_model = GenerativeModels.DiffusionModel(2, 250; 
    #     hidden_layers     = 8,
    #     res_net_layers    = 5,
    #     hidden_layer_size = 64,
    #     conditioning_dim  = 2
    # )
    generative_model = GenerativeModels.VariationalAutoencoder(2, 2, 3;
        hidden_layers     = 8,
        hidden_layer_size = 64,
        conditioning_dim  = 2
    )

    return GenerativeModelProtocol(generative_model, context_encoder, training_data)
end

protocol = get_protocol(75000)

train!(protocol;
   batchsize = 4096,
   epochs    = 3500,
   optimiser = Adam(; eta = 1.0E-3, beta = (0.95,0.999)),
   device    = reactant_device()
)

using Plots
using DifferentialEquations

function plot_data_gen_model(l::AbstractFloat, d::AbstractFloat, n_samples::Int = 75000)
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

function plot_data(l::AbstractFloat, d::AbstractFloat, n_samples::Int = 75000)
    data = make_data(l, d, n_samples)

    return histogram2d(
        data[1, :],
        data[2, :];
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

function plot_compare(n_samples::Int = 75000)
    params = (2.0, π/4.0)
    p1  = plot_data_gen_model(params[1], params[2], n_samples)
    plot!(p1, title = "Generative Model\nl = 2.0; d = π/4.0")
    p11 = plot_data(params[1], params[2], n_samples)
    plot!(p11, title = "Exact Distribution\nl = 2.0; d = π/4.0")

    params = (1.0, π/4.0)
    p2  = plot_data_gen_model(params[1], params[2], n_samples)
    plot!(p2, title = "l = 1.0; d = π/4.0")
    p22 = plot_data(params[1], params[2], n_samples)
    plot!(p22, title = "l = 1.0; d = π/4.0")

    params = (1.0, π/2.0)
    p3  = plot_data_gen_model(params[1], params[2], n_samples)
    plot!(p3, title = "l = 1.0; d = π/2.0")
    p33 = plot_data(params[1], params[2], n_samples)
    plot!(p33, title = "l = 1.0; d = π/2.0")

    return plot(p1,p11,p2,p22,p3,p33; layout = (3,2), size = (800, 950))
end

plot_compare()
