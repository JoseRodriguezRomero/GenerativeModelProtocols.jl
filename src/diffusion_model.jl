macro _dm_default_activation_function()
    return swish
end

function compatible_dm_model(β::Tuple{Vararg{AbstractFloat}}, denoiser_model::TabularDenoiser{LayerNames}) where {LayerNames}
    if length(β) != denoiser_model.T
        @error "Length of β must match the number of diffusion steps T in the denoiser model."
        return false
    end

    return true
end

@compat public DiffusionModel

"""
$TYPEDEF

A structure containing the general parameters needed to evaluate and train 
a Diffusion Model (DM). Once trained, its denoiser model can be used as a 
generative model.

# Structure Fields
$TYPEDFIELDS
"""
@kwdef struct DiffusionModel{LayerNames} <: AbstractGenerativeModel
    """Variance of the Gaussian noise added in each diffusion step."""
    β::Tuple{Vararg{AbstractFloat}}
    """Neural network parametrizing the denoising model, that is, a model that probabilisitically undoes the Gaussian noise."""
    denoiser_model::TabularDenoiser{LayerNames}
    """Number of training epochs for the VAE."""

    function DiffusionModel(β::Tuple{Vararg{AbstractFloat}}, denoiser_model::TabularDenoiser{LayerNames}) where LayerNames
        if !compatible_dm_model(β, denoiser_model)
            @error "Incompatible DiffusionModel architecture!"
            throw(MethodError(DiffusionModel, (β, denoiser_model)))
        end

        return new{LayerNames}(β, denoiser_model)
    end
end

DiffusionModel{LayerNames}(args...; kwargs...) where LayerNames = DiffusionModel(args...; kwargs...)

"""
    GenerativeModelProtocols.DiffusionModel(num_inputs::Int, β::Tuple{Vararg{AbstractFloat}};
        res_net_layers::Int = 3,
        hidden_layers::Int = 5,
        hidden_layer_size::Int = 32,
        activation_function::Function = swish,
        max_period::AbstractFloat = @tabular_denoiser_default_max_period)

Convenience constructor to create a `GenerativeModelProtocols.DiffusionModel`.

A default `denoiser_model` is created based on `num_inputs`.

# Arguments
 - `num_inputs::Int`: The dimensionality of the input data.
 - `β::Tuple{Vararg{AbstractFloat}}`: The variance of the Gaussian noise added in each diffusion step.

# Keyword Arguments
 - `res_net_layers::Int`: The number of residual layers.
 - `hidden_layers::Int`: The number of hidden layers in the time embedding MLP.
 - `hidden_layer_size::Int`: The size of the hidden layers.
 - `activation_function::Function`: The activation function to use.
 - `max_period::AbstractFloat`: The maximum period for the time embedding.
"""
function DiffusionModel(num_inputs::Int, β::Tuple{Vararg{AbstractFloat}};
    res_net_layers::Int = 3,
    hidden_layers::Int = 5,
    hidden_layer_size::Int = 32,
    activation_function::Function = swish,
    max_period::AbstractFloat = @tabular_denoiser_default_max_period)

    T = length(β)
    denoiser_model = TabularDenoiser(num_inputs;
        T                      = T,
        res_net_layers         = res_net_layers,
        hidden_layers          = hidden_layers,
        hidden_layer_size      = hidden_layer_size,
        activation_function    = activation_function,
        max_period             = max_period
    )
    return DiffusionModel(β, denoiser_model)
end

function _generative_model(::DiffusionModel)::GenerativeModel
    return diffusion_model
end

"""
    GenerativeModelProtocols.DiffusionModel(
        T::Int, β_start::FP, β_end::FP, denoiser_model::TabularDenoiser{LayerNames};
        res_net_layers::Int = 3,
        hidden_layers::Int = 5,
        hidden_layer_size::Int = 32,
        activation_function::Function = swish,
        max_period::AbstractFloat = @tabular_denoiser_default_max_period)
        where {LayerNames, FP<:AbstractFloat}

Convenience constructor to create a `GenerativeModelProtocols.DiffusionModel`.

This constructor initializes `β` with 
`collect(range(β_start, β_end, length=T))`.

# Arguments
 - `T::Int`: The number of diffusion steps.
 - `β_start::FP`: The variance of the Gaussian noise at the first step.
 - `β_end::FP`: The variance of the Gaussian noise at the last step.
 - `denoiser_model::TabularDenoiser{LayerNames}`: The neural network parametrizing the denoising model.

# Keyword Arguments
 - `res_net_layers::Int`: The number of residual layers.
 - `hidden_layers::Int`: The number of hidden layers in the time embedding MLP.
 - `hidden_layer_size::Int`: The size of the hidden layers.
 - `activation_function::Function`: The activation function to use.
 - `max_period::AbstractFloat`: The maximum period for the time embedding.
"""
function DiffusionModel(T::Int, β_start::FP, β_end::FP, denoiser_model::TabularDenoiser{LayerNames}) where {LayerNames, FP<:AbstractFloat}
    return DiffusionModel(Tuple(collect(range(β_start, β_end, length=T))), denoiser_model)
end

"""
    GenerativeModelProtocols.DiffusionModel(
        num_inputs::Int, T::Int = 5, β_start::FP = 1.0E-4, β_end::FP = 0.02;
        res_net_layers::Int = 3,
        hidden_layers::Int = 5,
        hidden_layer_size::Int = 32,
        activation_function::Function = swish,
        max_period::AbstractFloat = @tabular_denoiser_default_max_period)
        where {FP<:AbstractFloat}

Convenience constructor to create a `GenerativeModelProtocols.DiffusionModel`.

A default `denoiser_model` is created based on `num_inputs`. This constructor 
initializes `β` with `collect(range(β_start, β_end, length=T))`.

# Arguments
 - `num_inputs::Int`: The dimensionality of the input data.
 - `T::Int`: The number of diffusion steps.
 - `β_start::FP`: The variance of the Gaussian noise at the first step.
 - `β_end::FP`: The variance of the Gaussian noise at the last step.

# Keyword Arguments
 - `res_net_layers::Int`: The number of residual layers.
 - `hidden_layers::Int`: The number of hidden layers in the time embedding MLP.
 - `hidden_layer_size::Int`: The size of the hidden layers.
 - `activation_function::Function`: The activation function to use.
 - `max_period::AbstractFloat`: The maximum period for the time embedding.
"""
function DiffusionModel(num_inputs::Int, T::Int = 5, β_start::FP = 1.0E-4, β_end::FP = 0.02;
    res_net_layers::Int = 3,
    hidden_layers::Int = 5,
    hidden_layer_size::Int = 32,
    activation_function::Function = swish,
    max_period::AbstractFloat = @tabular_denoiser_default_max_period) where {FP<:AbstractFloat}

    denoiser_model = TabularDenoiser(num_inputs;
        T                      = T,
        res_net_layers         = res_net_layers,
        hidden_layers          = hidden_layers,
        hidden_layer_size      = hidden_layer_size,
        activation_function    = activation_function,
        max_period             = max_period
    )
    return DiffusionModel(T, β_start, β_end, denoiser_model)
end

function load_diffusion_model_parameters end

macro load_diffusion_model_parameters(saved_model, main_group_name, generative_model_group_name, tabular_denoiser_group_name)
    return :(load_diffusion_model_parameters($(esc(saved_model)); 
        $(main_group_name = esc(main_group_name)), 
        $(generative_model_group_name = esc(generative_model_group_name)),
        $(tabular_denoiser_group_name = esc(tabular_denoiser_group_name))
    ))
end

function DiffusionModel(saved_model::String; 
    main_group_name::String = @default_main_group_name,
    generative_model_group_name::String = @default_generative_model_group_name,
    tabular_denoiser_group_name::String = @default_tabular_denoiser_group_name)

    return @load_diffusion_model_parameters(saved_model, main_group_name, generative_model_group_name, tabular_denoiser_group_name)
end

function _default_optimiser(::DiffusionModel)
    return Adam(; eta = 1.0E-3, beta = (0.95,0.999))
end

function Base.display(model::DiffusionModel)
    println("$(Base.typename(typeof(model)).wrapper):")
    println("β              = $(summary(model.β))")
    println("denoiser_model = $(Base.typename(typeof(model.denoiser_model)).wrapper)")
end

function _input_size(model::DiffusionModel)::Int
    return _input_size(model.denoiser_model.input_projection)
end

function _latent_size(model::DiffusionModel)::Int
    return _input_size(model)
end 

function forward_diffusion(ᾱ, x₀, t, rng)
    FP = eltype(ᾱ)
    ϵ = randn_like(rng, x₀, FP, size(x₀))

    ᾱ_values = if ᾱ isa AbstractArray
        ᾱ
    else
        schedule = similar(t, FP, (length(ᾱ),))
        schedule .= collect(ᾱ)
        schedule
    end

    step_indices = similar(t, eltype(t), (length(ᾱ_values),))
    step_indices .= eltype(t).(1:length(ᾱ_values))
    timestep_mask = reshape(t, 1, :) .== reshape(step_indices, :, 1)
    ᾱₜ = reshape(sum(reshape(ᾱ_values, :, 1) .* timestep_mask, dims = 1), 1, :)
    xₜ = sqrt.(ᾱₜ) .* x₀ + sqrt.(FP(1.0) .- ᾱₜ) .* ϵ
    
    return xₜ, ϵ, rng
end

function _precision(model::DiffusionModel)
    return _precision(model.denoiser_model)
end

function forward_diffusion(model::DiffusionModel, x₀, t, rng)
    FP = _precision(model)
    β = FP.(model.β)
    α = FP(1.0) .- β
    ᾱ = cumprod(α)

    return forward_diffusion(ᾱ, x₀, t, rng)
end

function forward_diffusion(model::DiffusionModel, x₀, t::Int, rng)
    return forward_diffusion(model, x₀, [t], rng)
end

function _train!(protocol::GenerativeModelProtocol, model::DiffusionModel; 
    print_log::Bool, epochs::Int, print_epochs::Int, batchsize::Int, shuffle::Bool, 
    shuffle_epochs::Int, optimiser::AbstractRule, device::MLDataDevices.AbstractDevice, 
    precision::Function)

    T = eltype(precision([1.0]))
    training_data = T.(protocol.training_data)
    loader = load_data(training_data, batchsize, shuffle) |> device

    model.denoiser_model._ps[] = precision(model.denoiser_model._ps[]) |> device
    model.denoiser_model._st[] = precision(model.denoiser_model._st[]) |> device

    β = T.(model.β)
    α = T(1.0) .- β
    ᾱ = cumprod(α)
    ᾱ_device = collect(T.(ᾱ)) |> device

    log_trace = Dict{String,Vector}()
    log_trace["Mean MSE"] = zeros(T, epochs)
    num_steps = model.denoiser_model.T |> device

    denoiser_model = _to_named_tuple(model.denoiser_model)
    ps = precision(model.denoiser_model._ps[]) |> device
    st = precision(model.denoiser_model._st[]) |> device

    function _dm_train_step!(x, p_current, s_current, o_current, rng)
        _objective = (p, s, rng) -> begin
            rng_trace = Lux.replicate(rng)
            batch_size = size(x, 2)

            t_uniform = similar(x, (batch_size,))
            rand!(rng_trace, t_uniform)

            t_raw = floor.(t_uniform .* num_steps) .+ T(1.0)
            t_raw_int = Int.(t_raw)
            xₜ, ϵ_true, rng_trace = forward_diffusion(ᾱ_device, x, t_raw_int, rng_trace)

            ϵ_pred, s_new = _eval_base_tabular_denoiser(denoiser_model, xₜ, t_raw, p, s)
            return mean(abs2, ϵ_pred .- ϵ_true), s_new, rng_trace
        end

        loss_grads = Enzyme.make_zero(p_current)

        Enzyme.autodiff(
            Enzyme.set_runtime_activity(Enzyme.Reverse),
            Enzyme.Const((p, s, rng) -> _objective(p, s, rng)[1]),
            Enzyme.Active,
            Enzyme.Duplicated(p_current, loss_grads),
            Enzyme.Const(s_current),
            Enzyme.Const(rng)
        )

        loss_val, s_updated, rng_updated = _objective(p_current, s_current, rng)
        o_updated, p_updated = Optimisers.update(o_current, p_current, loss_grads)

        return loss_val, p_updated, s_updated, o_updated, rng_updated
    end

    opt_state = _initial_step(model.denoiser_model, ps, st, optimiser)
    _train_step!, opt_state, rng = _train_step_device_dispatch(device, _dm_train_step!, loader, opt_state)

    if print_log; println("Training Diffusion Model...") end
    for epoch in 1:epochs
        epoch_loss = T(0.0)

        if (epoch % shuffle_epochs == 0) && shuffle
            loader = load_data(training_data, batchsize, shuffle) |> device
        end

        for x₀ in loader
            loss, opt_state, rng = _train_step!(x₀, opt_state, rng)
            epoch_loss += loss
        end

        mean_loss = epoch_loss / length(loader)
        log_trace["Mean MSE"][epoch] = mean_loss

        if print_log && (epoch % print_epochs == 0 || epoch == 1)
            loss_tuple = ("Mean MSE Loss", mean_loss)
            _print_trace_iter(epoch, epochs; loss = loss_tuple)
        end
    end
    if print_log; println("Training complete!") end

    model.denoiser_model._ps[] = opt_state.parameters |> cpu_device()
    model.denoiser_model._st[] = opt_state.states |> cpu_device()

    return log_trace
end

function _encode(model::DiffusionModel, x::Matrix)::Matrix
    z, _, _ = forward_diffusion(model, x, model.denoiser_model.T, Random.default_rng())
    return z
end

function _encode(model::DiffusionModel, x::Vector)::Vector
    return _encode(model, reshape(x, :, 1))[:]
end

function _decode(model::DiffusionModel, z::Matrix)::Matrix
    FP = _precision(model)

    β = FP.(model.β)
    α = FP(1.0) .- β
    ᾱ = cumprod(α)

    x = z
    for t in model.denoiser_model.T:-1:1
        t_batch = FP.(fill(t, size(z, 2)))
        ϵ_pred = model.denoiser_model(x, t_batch)
        x_mean = (x .- (β[t] / sqrt(FP(1.0) - ᾱ[t])) .* ϵ_pred) ./ sqrt(α[t]) 
        
        if t > 1
            σ_t = sqrt(β[t] * (FP(1.0) - ᾱ[t-1]) / (FP(1.0) - ᾱ[t]))
            x = FP.(x_mean .+ σ_t .* randn_like(x, FP, size(x)))
        else
            x = FP.(x_mean)
        end
    end
    
    return x
end

function _decode(model::DiffusionModel, z::Vector)::Vector
    return _decode(model, reshape(z, :, 1))[:]
end

function _eval(model::DiffusionModel, n_samples::Int)
    num_features = _output_size(model.denoiser_model.output_projection)
    z = randn_like([_precision(model).(1.0)], (num_features, n_samples))
    
    return _decode(model, z)
end

function _eval(model::DiffusionModel)
    return _eval(model, 1)[:]
end
