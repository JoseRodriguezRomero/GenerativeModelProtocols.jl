TabularDenoiser = GenerativeModelProtocols.TabularDenoiser

macro _dm_default_activation_function()
    return swish
end

function compatible_dm_model(
    β::Tuple{Vararg{AbstractFloat}}, 
    denoiser_model::TabularDenoiser{LayerNames}
) where {LayerNames}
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
        max_period::AbstractFloat = @tabular_denoiser_default_max_period
    )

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
function DiffusionModel(
    num_inputs::Int, 
    β::Tuple{Vararg{AbstractFloat}};
    res_net_layers::Int           = 3,
    hidden_layers::Int            = 5,
    hidden_layer_size::Int        = 32,
    activation_function::Function = swish,
    max_period::AbstractFloat     = @tabular_denoiser_default_max_period,
    conditioning_dim::Int         = 0
)
    T = length(β)
    denoiser_model = TabularDenoiser(num_inputs;
        T                      = T,
        res_net_layers         = res_net_layers,
        hidden_layers          = hidden_layers,
        hidden_layer_size      = hidden_layer_size,
        activation_function    = activation_function,
        max_period             = max_period,
        conditioning_dim       = conditioning_dim
    )
    return DiffusionModel(β, denoiser_model)
end

function _generative_model(::DiffusionModel)::GenerativeModel
    return GenerativeModelProtocols.diffusion_model
end

"""
    GenerativeModelProtocols.DiffusionModel(
        T::Int, 
        β_start::FP, 
        β_end::FP, 
        denoiser_model::TabularDenoiser{LayerNames};
        res_net_layers::Int = 3,
        hidden_layers::Int = 5,
        hidden_layer_size::Int = 32,
        activation_function::Function = swish,
        max_period::AbstractFloat = @tabular_denoiser_default_max_period
    ) where {LayerNames, FP<:AbstractFloat}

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
function DiffusionModel(
    T::Int, 
    β_start::FP, 
    β_end::FP, 
    denoiser_model::TabularDenoiser{LayerNames}
) where {LayerNames, FP<:AbstractFloat}
    return DiffusionModel(Tuple(collect(range(β_start, β_end, length=T))), denoiser_model)
end

"""
    GenerativeModelProtocols.DiffusionModel(
        num_inputs::Int, T::Int = 5, β_start::FP = 1.0E-4, β_end::FP = 0.02;
        res_net_layers::Int = 3,
        hidden_layers::Int = 5,
        hidden_layer_size::Int = 32,
        activation_function::Function = swish,
        max_period::AbstractFloat = @tabular_denoiser_default_max_period
    ) where {FP<:AbstractFloat}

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
 - `conditioning_dim::Int`: The number of conditioning variables.
"""
function DiffusionModel(
    num_inputs::Int, 
    T::Int                        = 5, 
    β_start::FP                   = 1.0E-4,
    β_end::FP                     = 0.02;
    res_net_layers::Int           = 3,
    hidden_layers::Int            = 5,
    hidden_layer_size::Int        = 32,
    activation_function::Function = swish,
    max_period::AbstractFloat     = @tabular_denoiser_default_max_period,
    conditioning_dim::Int         = 0
) where {FP<:AbstractFloat}
    denoiser_model = TabularDenoiser(
        num_inputs;
        T                      = T,
        res_net_layers         = res_net_layers,
        hidden_layers          = hidden_layers,
        hidden_layer_size      = hidden_layer_size,
        activation_function    = activation_function,
        max_period             = max_period,
        conditioning_dim       = conditioning_dim
    )
    return DiffusionModel(T, β_start, β_end, denoiser_model)
end

function load_diffusion_model_parameters end

macro load_diffusion_model_parameters(
    saved_model, 
    main_group_name, 
    generative_model_group_name, 
    tabular_denoiser_group_name
)
    return :(load_diffusion_model_parameters($(esc(saved_model)); 
        $(main_group_name             = esc(main_group_name)), 
        $(generative_model_group_name = esc(generative_model_group_name)),
        $(tabular_denoiser_group_name = esc(tabular_denoiser_group_name))
    ))
end

function DiffusionModel(
    saved_model::String; 
    main_group_name::String             = @default_main_group_name,
    generative_model_group_name::String = @default_generative_model_group_name,
    tabular_denoiser_group_name::String = @default_tabular_denoiser_group_name
)
    return @load_diffusion_model_parameters(
        saved_model, 
        main_group_name, 
        generative_model_group_name, 
        tabular_denoiser_group_name
    )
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
    return _input_size(model.denoiser_model)
end

function _output_size(model::DiffusionModel)::Int
    return _output_size(model.denoiser_model)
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

function _train!(
    protocol::GenerativeModelProtocol, 
    model::DiffusionModel; 
    print_log::Bool, 
    epochs::Int, 
    print_epochs::Int, 
    batchsize::Int, 
    shuffle::Bool, 
    shuffle_epochs::Int, 
    optimiser::AbstractRule, 
    device::MLDataDevices.AbstractDevice, 
    precision::Function
)
    T = eltype(precision([1.0]))

    context_encoder = protocol.context_encoder
    denoiser_model = _to_named_tuple(model.denoiser_model)
    model_ps = (; model = (; denoiser_model = model.denoiser_model._ps[]))
    model_st = (; model = (; denoiser_model = model.denoiser_model._st[]))
    ps = precision(merge(model_ps, context_encoder._ps[])) |> device
    st = precision(merge(model_st, context_encoder._st[])) |> device

    n_cond_vars = input_size(context_encoder)
    y_training = protocol.training_data[1:n_cond_vars,:]
    x_training = protocol.training_data[(n_cond_vars+1):end,:]

    training_batches = (T.(y_training), T.(x_training))
    loader = _load_data(training_batches, batchsize, shuffle) |> device

    β = T.(model.β)
    α = T(1.0) .- β
    ᾱ = cumprod(α)
    ᾱ_device = collect(T.(ᾱ)) |> device

    log_trace = Dict{String,Vector}()
    log_trace["Mean MSE"] = zeros(T, epochs)
    num_steps = model.denoiser_model.T |> device

    function _dm_train_step!(batch, p_current, s_current, o_current, rng)
        if n_cond_vars == 0
            x = batch[2]
            y = similar(x, T, 0, size(x, 2))
        else
            y, x = batch
        end

        _objective = (context_encoder, p, s, rng) -> begin
            rng_trace = Lux.replicate(rng)
            batch_size = size(x, 2)

            y_encoded = _eval(context_encoder, y, p, s)

            t_uniform = similar(x, (batch_size,))
            rand!(rng_trace, t_uniform)

            t_raw = floor.(t_uniform .* num_steps) .+ T(1.0)
            t_raw_int = Int.(t_raw)
            xₜ, ϵ_true, rng_trace = forward_diffusion(ᾱ_device, x, t_raw_int, rng_trace)

            ϵ_pred, s_new = _sample_base_tabular_denoiser(
                denoiser_model,
                y_encoded,
                xₜ,
                t_raw, 
                p.model.denoiser_model,
                s.model.denoiser_model
            )

            s_new = merge(s, (; model = merge(
                s.model, 
                (; denoiser_model = s_new)
            )))

            return mean(abs2, ϵ_pred .- ϵ_true), s_new, rng_trace
        end

        loss_grads = Enzyme.make_zero(p_current)

        Enzyme.autodiff(
            Enzyme.set_runtime_activity(Enzyme.Reverse),
            Enzyme.Const(
                (context_encoder, p, s, rng) ->
                    _objective(context_encoder, p, s, rng)[1]
            ),
            Enzyme.Active,
            Enzyme.Const(context_encoder),
            Enzyme.Duplicated(p_current, loss_grads),
            Enzyme.Const(s_current),
            Enzyme.Const(rng)
        )

        loss_val, s_updated, rng_updated = _objective(context_encoder, p_current, s_current, rng)
        o_updated, p_updated = Optimisers.update(o_current, p_current, loss_grads)

        return loss_val, p_updated, s_updated, o_updated, rng_updated
    end

    opt_state = _initial_step(model.denoiser_model, ps, st, optimiser)
    _train_step!, opt_state, rng = _train_step_device_dispatch(device, _dm_train_step!, loader, opt_state)

    if print_log; println("Training Diffusion Model...") end
    for epoch in 1:epochs
        epoch_loss = T(0.0)

        if (epoch % shuffle_epochs == 0) && shuffle
            loader = _load_data(training_batches, batchsize, shuffle) |> device
        end

        for batch in loader
            loss, opt_state, rng = _train_step!(batch, opt_state, rng)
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

    trained_ps_model = opt_state.parameters.model.denoiser_model |> cpu_device()
    trained_st_model = opt_state.states.model.denoiser_model |> cpu_device()

    trained_ps_context_encoder = opt_state.parameters.context_encoder |> cpu_device()
    trained_st_context_encoder = opt_state.states.context_encoder |> cpu_device()

    model.denoiser_model._ps[] = trained_ps_model
    model.denoiser_model._st[] = trained_st_model

    protocol.context_encoder._ps[] = (; context_encoder = trained_ps_context_encoder)
    protocol.context_encoder._st[] = (; context_encoder = trained_st_context_encoder)

    return log_trace
end

function _encode(model::DiffusionModel, ::AbstractMatrix, x::AbstractMatrix)::AbstractMatrix
    z, _, _ = forward_diffusion(model, x, model.denoiser_model.T, Random.default_rng())
    return z
end

function _decode(model::DiffusionModel, y::AbstractMatrix, z::AbstractMatrix, noise = nothing)::AbstractMatrix
    FP = _precision(model)
    num_features = size(z, 1)
    num_steps = model.denoiser_model.T
    β = collect(FP.(model.β))
    α = FP(1) .- β
    ᾱ = cumprod(α)

    x = z
    if num_steps > 1
        timesteps = collect(FP, num_steps:-1:2)
        coefficients = β[num_steps:-1:2] ./
            sqrt.(FP(1) .- ᾱ[num_steps:-1:2])
        denominators = sqrt.(α[num_steps:-1:2])
        sigmas = sqrt.(
            β[num_steps:-1:2] .*
            (FP(1) .- ᾱ[(num_steps - 1):-1:1]) ./
            (FP(1) .- ᾱ[num_steps:-1:2])
        )

        noise_steps = isnothing(noise) ?
            randn_like(z, FP, (num_features, size(z, 2), num_steps - 1)) :
            noise[:, :, num_steps:-1:2]
        reference = noise_steps[1:1, :, :]
        expand_values(values) = reshape(FP.(values), 1, 1, num_steps - 1)
        constant_plane(values) = reference .- reference .+ expand_values(values)
        scan_input = cat(
            constant_plane(timesteps),
            constant_plane(coefficients),
            constant_plane(denominators),
            constant_plane(sigmas),
            noise_steps;
            dims = 1,
        )

        x = _scan((state, input) -> begin
            timestep = fill(FP(input[1, 1]), size(state, 2))
            coefficient = FP(input[2, 1])
            denominator = FP(input[3, 1])
            sigma = FP(input[4, 1])
            epsilon = input[5:(num_features + 4), :]
            epsilon_pred = model.denoiser_model(y, state, timestep)
            return FP.((state .- coefficient .* epsilon_pred) ./ denominator .+ sigma .* epsilon)
        end, x, scan_input; input_axis = 3)
    end

    coefficient = β[1] / sqrt(FP(1) - ᾱ[1])
    epsilon_pred = model.denoiser_model(y, x, fill(FP(1), size(x, 2)))
    return FP.((x .- coefficient .* epsilon_pred) ./ sqrt(α[1]))
end

function _sample(model::DiffusionModel, y::AbstractMatrix, n_samples::Number)
    FP = _precision(model)
    num_features = _output_size(model.denoiser_model.output_projection)
    num_steps = model.denoiser_model.T
    noise = randn_like([FP(1)], (num_features, n_samples, num_steps))
    return _decode(model, y, noise[:, :, 1], noise)
end
