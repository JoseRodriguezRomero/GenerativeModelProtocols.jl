include("base.jl")

function get_protocol(num_samples::Int)
    training_data = make_data(num_samples)
    context_encoder = ContextEncoders.Chain(2, 2)
    generative_model = GenerativeModels.DiffusionModel(2, 250; 
        hidden_layers     = 8,
        res_net_layers    = 5,
        hidden_layer_size = 64,
        conditioning_dim  = 2
    )

    return GenerativeModelProtocol(generative_model, context_encoder, training_data)
end

protocol = get_protocol(75000)

train!(protocol;
    β         = 0.1,
    batchsize = 4096,
    epochs    = 3500,
    optimiser = Adam(; eta = 1.0E-3, beta = (0.95,0.999)),
    device    = reactant_device()
)

plot_compare("plots/dm_conditional_variables_example.pdf", "Diffusion Model")
