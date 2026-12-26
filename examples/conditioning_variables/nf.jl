include("base.jl")

num_samples = 75000

training_data = make_data(num_samples)
context_encoder = ContextEncoders.Chain(2, 2)
generative_model = GenerativeModels.NormalizingFlow(2;
    hidden_layers     = 8,
    hidden_layer_size = 64,
    conditioning_dim  = 2
)

protocol = GenerativeModelProtocol(generative_model, context_encoder, training_data)

train!(protocol;
    batchsize = 4096,
    epochs    = 3500,
    optimiser = Adam(; eta = 1.0E-3, beta = (0.95,0.999)),
    device    = reactant_device()
)

plot_compare("plots/nf_conditional_variables_example.pdf", "Normalizing Flow")
