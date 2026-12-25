macro _gmm_default_activation_function()
    return swish
end

function _gmm_default_predictor_network(input_size::Int, k::Int,
    hidden_layers::Int, hidden_layer_size::Int, activation_function::Function)

    if hidden_layers < 0
        throw(ArgumentError("hidden_layers must be nonnegative"))
    elseif hidden_layers == 0
        return Chain(Dense(input_size => k))
    else
        layers = (Dense(input_size => hidden_layer_size, activation_function; init_weight=Lux.kaiming_uniform, init_bias=Lux.zeros32),)
        for _ in 1:(hidden_layers - 1)
            layers = (layers..., Dense(hidden_layer_size => hidden_layer_size, activation_function; init_weight=Lux.kaiming_uniform, init_bias=Lux.zeros32))
        end
        layers = (layers..., Dense(hidden_layer_size => k))
        return Chain(layers...)
    end
end

function compatible_gmm_model(log_σ²::Matrix{F}, μ::Matrix{F}, predictor_network::Chain, p::Vector{F}) where {F<:AbstractFloat}
    if size(μ, 1) != size(log_σ², 1)
        @error "Incompatible GMM model: μ and log_σ² must have the same number of rows (clusters)."
        return false
    end

    if length(p) != size(log_σ², 1)
        @error "Incompatible GMM model: p must have the same length as the number of rows in log_σ² (clusters)."
        return false
    end

    if !all(isfinite, p) || any(p .< zero(F)) || !isfinite(sum(p)) || sum(p) <= zero(F)
        @error "Incompatible GMM model: p must be a valid probability distribution (non-negative, finite, and sums to 1)."
        return false
    end

    if !isapprox(sum(p), one(F); atol=1.0E-6, rtol=1.0E-6)
        @error "Incompatible GMM model: p must sum to 1, but it sums to $(sum(p))."
        return false
    end

    if size(log_σ², 2) != size(μ, 2)
        @error "Incompatible GMM model: log_σ² and μ must have the same number of columns (input dimensions)."
        return false
    end

    if (_input_size(predictor_network) != size(log_σ², 2))
        @error "Incompatible GMM model: predictor_network input size does not match log_σ² column count."
        return false
    end

    if (_output_size(predictor_network) != size(log_σ², 1))
        @error "Incompatible GMM model: predictor_network output size does not match log_σ² row count."
        return false
    end

    return true
end

@compat public GaussianMixtureModel

"""
$TYPEDEF

A structure containing the general parameters needed to evaluate and train a 
Gaussian Mixture Model (GMM). Once trained, it can be used a generative model.

# Structure Fields
$TYPEDFIELDS
"""
@kwdef struct GaussianMixtureModel{F<:AbstractFloat} <: AbstractCategoricalGenerativeModel
    """Logarithm of the variance of each Gaussian cluster."""
    log_σ²::Matrix{F}
    """Mean values of the Gaussian clusters of the model."""
    μ::Matrix{F}
    """Neural network parametrizing the likelihood of some input stemming from a given cluster."""
    predictor_network::Chain
    """Vector containing the categorical probabilities of each cluster."""
    p::Vector{F}
    """Trained parameters of the predictor model. Users should not access these directly."""
    _ps::Ref{<:NamedTuple} = Ref{NamedTuple}(NamedTuple())
    """Trained state of the predictor model. Users should not access these directly."""
    _st::Ref{<:NamedTuple} = Ref{NamedTuple}(NamedTuple())

    function GaussianMixtureModel(
        log_σ²::Matrix{F}, 
        μ::Matrix{F}, 
        predictor_network::Chain, 
        p::Vector{F},
        _ps::Ref{<:NamedTuple},
        _st::Ref{<:NamedTuple}
        ) where {F<:AbstractFloat}

        if !compatible_gmm_model(log_σ², μ, predictor_network, p)
            @error "Incompatible GaussianMixtureModel architecture!"
            throw(MethodError(GaussianMixtureModel, (log_σ², μ, predictor_network, p)))
        end

        if isempty(_ps[]) || isempty(_st[])
            _ps_val, _st_val = Lux.setup(Random.default_rng(), (predictor_network = predictor_network,))
            _ps[] = _ps_val
            _st[] = _st_val
        end

        return new{F}(log_σ², μ, predictor_network, p, _ps, _st)
    end
end

GaussianMixtureModel{F}(args...; kwargs...) where {F<:AbstractFloat} = GaussianMixtureModel(args...; kwargs...)

"""
    GenerativeModelProtocols.GaussianMixtureModel(input_size::Int, k::Int;
        hidden_layers::Int = 5,
        hidden_layer_size::Int = 32,
        activation_function::Function = @_gmm_default_activation_function)

Convenience constructor that creates a 
`GenerativeModelProtocols.GaussianMixtureModel` using default predictor network 
architecture.

# Arguments
 - `input_size::Int`: The dimensionality of the input data.
 - `k::Int`: The number of Gaussian clusters in the model.

# Keyword Arguments
 - `hidden_layers::Int`: The number of hidden layers in the predictor network.
 - `hidden_layer_size::Int`: The number of hidden units in the predictor network.
 - `activation_function::Function`: The activation function used in the predictor network.
"""
function GaussianMixtureModel(input_size::Int, k::Int;
    hidden_layers::Int            = 5,
    hidden_layer_size::Int        = 32,
    activation_function::Function = @_gmm_default_activation_function)

    if input_size <= 0 || k <= 0 || hidden_layer_size <= 0
        throw(ArgumentError("input_size, k, and hidden_layer_size must be positive"))
    end

    return GaussianMixtureModel(;
        log_σ²            = zeros(Float64,k,input_size),
        μ                 = zeros(Float64,k,input_size),
        predictor_network = _gmm_default_predictor_network(input_size, k, hidden_layers, hidden_layer_size, activation_function),
        p                 = ones(Float64,k) ./ Float64(k)
    )
end

function load_gaussian_mixture_parameters end

macro load_gaussian_mixture_parameters(saved_model, main_group_name, generative_model_group_name)
    return :(load_gaussian_mixture_parameters($(esc(saved_model));
        $(main_group_name = esc(main_group_name)),
        $(generative_model_group_name = esc(generative_model_group_name))
    ))
end

function GaussianMixtureModel(saved_model::String; 
    main_group_name = @default_main_group_name,
    generative_model_group_name = @default_generative_model_group_name)

    return @load_gaussian_mixture_parameters(saved_model, main_group_name, generative_model_group_name)
end

function _default_optimiser(::GaussianMixtureModel)
    return Adam(; eta = 1.0E-4, beta = (0.95,0.999))
end

function Base.display(model::GaussianMixtureModel)
    print_padding = @default_print_padding
    println("$(summary(model)):")
    println("μ      = $(summary(model.μ))")
    println("log_σ² = $(summary(model.log_σ²))")
    println("p      = $(summary(model.p))")
    println("")

    println("predictor_network: ")
    _print_chains(model.predictor_network, print_padding)
end

function _input_size(model::GaussianMixtureModel)::Int
    return _input_size(model.predictor_network)
end

function _output_size(model::GaussianMixtureModel)::Int
    return size(model.log_σ², 2)
end

function _latent_size(model::GaussianMixtureModel)::Int
    return size(model.log_σ², 1)
end 

function _generative_model(::GaussianMixtureModel)::GenerativeModel
    return gaussian_mixture_model
end

function log_gaussian_pdf_matrix(X, μ, log_σ²)
    T = eltype(μ)
    D = size(X, 1)
    K = size(μ, 1)
    
    X_3d = reshape(X, D, 1, :)
    μ_3d = reshape(transpose(μ), D, K, 1)
    inv_σ²_3d = reshape(transpose(exp.(-log_σ²)), D, K, 1)
    log_det_3d = reshape(sum(log_σ², dims=2), 1, K, 1) 
    
    diff = X_3d .- μ_3d                                
    mahalanobis = sum((diff .^ 2) .* inv_σ²_3d, dims=1) 
    
    log_P = dropdims(-T(0.5) .* (D * T(log(2π)) .+ log_det_3d .+ mahalanobis), dims=1)
    
    return log_P
end

function _train!(protocol::GenerativeModelProtocol, model::GaussianMixtureModel; 
    print_log::Bool, epochs::Int, print_epochs::Int, batchsize::Int, shuffle::Bool, 
    shuffle_epochs::Int, optimiser::AbstractRule, device::MLDataDevices.AbstractDevice, 
    precision::Function)

    T = eltype(precision([1.0]))
    training_data_device = T.(protocol.training_data) |> device
    model_μ_device = T.(model.μ) |> device
    model_log_σ²_device = T.(model.log_σ²) |> device

    K = _latent_size(model) |> device

    predictor = model.predictor_network
    ps = precision(model._ps[]) |> device
    st = precision(model._st[]) |> device

    log_trace = Dict{String,Vector}()
    log_trace["Mean Log-Likelihood"] = zeros(T, epochs)

    function _compute_gaussian_kernels(μ, log_σ², ps, st)
        pred_out, st_pred = predictor(training_data_device, ps.predictor_network, st.predictor_network)
        π_network_all = softmax(pred_out, dims=1) 
        log_P_all = precision(log_gaussian_pdf_matrix(training_data_device, μ, log_σ²))
        
        log_joint_all = log.(π_network_all .+ T(1.0E-8)) .+ log_P_all 
        
        max_log = maximum(log_joint_all, dims=1)          
        sum_exp = sum(exp.(log_joint_all .- max_log), dims=1) 
        log_total = max_log .+ log.(sum_exp)          
        
        γ_all = exp.(log_joint_all .- log_total)
        epoch_loss = -mean(log_total)

        N_k = sum(γ_all, dims=2)
        N_k_stable = N_k .+ T(1.0E-8)

        next_μ = (γ_all * transpose(training_data_device)) ./ N_k_stable

        active_components = N_k .> T(1.0E-6)
        next_μ = ifelse.(active_components, next_μ, μ)
        
        X_3d = reshape(training_data_device, size(training_data_device, 1), 1, :)
        μ_3d = reshape(transpose(next_μ), size(training_data_device, 1), K, 1)
        γ_3d = reshape(γ_all, 1, K, :)
        
        diff_sq = (X_3d .- μ_3d) .^ 2 
        variance_matrix = dropdims(sum(γ_3d .* diff_sq, dims=3), dims=3) ./ transpose(N_k_stable)
        
        variance_matrix .= max.(variance_matrix, T(0.0025))
        next_log_σ² = identity.(transpose(log.(variance_matrix)))
        next_log_σ² = ifelse.(active_components, next_log_σ², log_σ²)

        return epoch_loss, γ_all, next_μ, next_log_σ², (predictor_network = st_pred,)
    end

    function _predictor_train_step!(data_batch, p_current, s_current, o_current, rng)
        x_batch = precision(data_batch[1])
        γ_batch = precision(data_batch[2])

        logitcrossentropy = CrossEntropyLoss(; logits=Val(true))

        function _objective(predictor, p, s, rng)
            pred, s_pred = predictor(x_batch, p.predictor_network, s.predictor_network)
            return logitcrossentropy(pred, γ_batch), (predictor_network = s_pred,), rng
        end
        
        loss_grads = Enzyme.make_zero(p_current)

        Enzyme.autodiff(
            Enzyme.set_runtime_activity(Enzyme.Reverse),
            Enzyme.Const((predictor, p, s, rng) -> _objective(predictor, p, s, rng)[1]),
            Enzyme.Active,
            Enzyme.Const(predictor),
            Enzyme.Duplicated(p_current, loss_grads),
            Enzyme.Const(s_current),
            Enzyme.Const(rng)
        )

        loss_val, s_updated, next_rng = _objective(predictor, p_current, s_current, rng)
        o_updated, p_updated = Optimisers.update(o_current, p_current, loss_grads)

        return loss_val, p_updated, s_updated, o_updated, next_rng
    end

    compute_gaussian_kernels = _function_device_dispatch(device, _compute_gaussian_kernels, model_μ_device, model_log_σ²_device, ps, st)
    _, γ_all, model_μ_device, model_log_σ²_device, st = compute_gaussian_kernels(model_μ_device, model_log_σ²_device, ps, st)

    opt_state = _initial_step(model.predictor_network, ps, st, optimiser)
    loader = _load_data((training_data_device, γ_all) |> cpu_device(), batchsize, shuffle) |> device

    _train_step!, opt_state, rng = _train_step_device_dispatch(device, _predictor_train_step!, loader, opt_state)

    if print_log; println("Training GMM via Global EM...") end
    for epoch in 1:epochs
        epoch_loss, γ_all, model_μ_device, model_log_σ²_device, st = compute_gaussian_kernels(model_μ_device, model_log_σ²_device, ps, st)

        if (epoch % shuffle_epochs == 0) && shuffle
            loader = _load_data((training_data_device, γ_all) |> cpu_device(), batchsize, shuffle) |> device
        end

        for (x_batch, γ_batch) in loader
            _, opt_state, rng = _train_step!((x_batch, γ_batch), opt_state, rng)
        end

        mean_loss = T(-1.0) * epoch_loss
        log_trace["Mean Log-Likelihood"][epoch] = mean_loss

        if print_log && (epoch % print_epochs == 0 || epoch == 1)
            loss_tuple = ("Mean Log-Likelihood", mean_loss)
            _print_trace_iter(epoch, epochs; loss = loss_tuple)
        end
    end
    if print_log; println("Training complete!") end

    function _load_model!(dst, src)
        dst[:] = (src |> cpu_device())[:]
    end

    _load_model!(model.μ, model_μ_device)
    _load_model!(model.log_σ², model_log_σ²_device)

    model._ps[] = opt_state.parameters |> cpu_device()
    model._st[] = opt_state.states |> cpu_device()

    predictor_logits = first(model.predictor_network(
        T.(protocol.training_data),
        model._ps[].predictor_network,
        model._st[].predictor_network
    ))
    p = mean(softmax(predictor_logits, dims=1), dims=2)
    model.p[:] = p[:] ./ sum(p)

    return log_trace
end

function _precision(model::GaussianMixtureModel)
    return eltype(model._ps[].predictor_network[1].weight)
end

function _sample(model::GaussianMixtureModel, category::Number, n_samples::Number)
    T = _precision(model)
    D = size(model.μ, 2)
    synthetic_X = randn_like(model.μ, (D, n_samples))
    σ = exp.(T(0.5) .* model.log_σ²)
    
    for i in 1:n_samples
        for d in 1:D
            synthetic_X[d, i] = model.μ[category, d] + σ[category, d] * synthetic_X[d, i]
        end
    end
    
    return synthetic_X
end

function _sample(model::GaussianMixtureModel, n_samples::Number)
    D = size(model.μ, 2)

    T = _precision(model)
    cum_p = cumsum(T.(model.p))
    cum_p ./= cum_p[end]
    noise = randn_like(model.μ, T, (D, n_samples))
    uniform = rand_like(noise[1:1, :], T)
    lower_bounds = vcat(zero(T), cum_p[1:(end - 1)])
    selected = (uniform .>= reshape(lower_bounds, :, 1)) .& (uniform .< reshape(cum_p, :, 1))
    selected = T.(selected)

    means = transpose(T.(model.μ)) * selected
    standard_deviations = transpose(exp.(T(0.5) .* T.(model.log_σ²))) * selected
    return means .+ standard_deviations .* noise
end

function _sample(model::GaussianMixtureModel)
    return _sample(model, 1)[:]
end

function _categorize_predictor(model::GaussianMixtureModel, x)
    ps = model._ps[].predictor_network
    st = model._st[].predictor_network

    if _is_scan_tracing_input(x)
        return first(_apply_chain(model.predictor_network, ps, st, x))
    end
    
    return first(model.predictor_network(x, ps, st))
end

function _categorize(model::GaussianMixtureModel, x::AbstractMatrix)::AbstractMatrix 
    T = eltype(x)
    pred_out = _categorize_predictor(model, T.(x))
    return softmax(pred_out, dims=1)
end

function _categorize(model::GaussianMixtureModel, x::AbstractVector)::AbstractVector 
    T = eltype(x)
    pred_out = _categorize_predictor(model, T.(x))
    return softmax(pred_out, dims=1)
end
