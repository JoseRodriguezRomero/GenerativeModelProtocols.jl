using Lux, Optimisers
using GenerativeModelProtocols
using Reactant

function make_data(num_samples)
    t = (2.0*π) .* rand(Float64,num_samples)

    x_noise = 0.05 .* randn(Float64,num_samples)
    y_noise = 0.05 .* randn(Float64,num_samples)

    l = 2.0 .* rand(Float64,num_samples)
    x = cos.(t) .+ x_noise
    y = sin.(l .* t) .+ y_noise
    
    return l, x, y
end

num_samples = 25000
l_train, x_train, y_train = make_data(num_samples)
train_data = collect(transpose(hcat(l_train, x_train, y_train)))


model = GenerativeModelProtocols.VariationalAutoencoder(2, 2; conditioning_variables = 1)
protocol = GenerativeModelProtocol(model, train_data)

train!(protocol; 
   β         = 0.1,
   batchsize = 1024,
   epochs    = 1500,
   optimiser = Adam(; eta = 1.0E-3, beta = (0.95,0.999)),
   device    = reactant_device()
)

