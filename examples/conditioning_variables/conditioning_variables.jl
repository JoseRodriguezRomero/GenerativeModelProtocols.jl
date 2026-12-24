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
    
    return l, d, x, y
end

function get_protocol(num_samples::Int)
    l_train, d_train, x_train, y_train = make_data(num_samples)
    train_data = collect(transpose(hcat(l_train, d_train, x_train, y_train)))

    context_encoder = ContextEncoders.Chain(2, 2)
    model = GenerativeModelProtocols.NormalizingFlow(2; conditioning_dim = 2)
    protocol = GenerativeModelProtocol(model, context_encoder, train_data)

    return protocol
end

protocol = get_protocol(75000)

train!(protocol;
#    β         = 0.1,
   batchsize = 512,
   epochs    = 3500,
   optimiser = Adam(; eta = 1.0E-3, beta = (0.95,0.999)),
   device    = reactant_device()
)

using Plots
using DifferentialEquations

function make_data(l::AbstractFloat, d::AbstractFloat, n_samples::Int = 5000)
    cond_vars = repeat([l, d], 1, n_samples)
    syn_data = protocol(cond_vars, n_samples)
    return scatter(syn_data[1,:], syn_data[2,:])
end

make_data(2.0, π / 3.0)
