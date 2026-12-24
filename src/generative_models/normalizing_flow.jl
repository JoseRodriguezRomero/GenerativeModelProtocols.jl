macro _nf_default_activation_function()
    return swish
end

function default_velocity_field(
    input_size::Int,
    conditioned_variables::Int,
    hidden_layers::Int, 
    hidden_layer_size::Int, 
    activation_function::Function
)
    if hidden_layers == 0
        return Chain(Dense((input_size + conditioned_variables + 1) => input_size))
    else
        layers = (Dense((input_size + conditioned_variables + 1) => hidden_layer_size, activation_function),)
        for _ in 1:(hidden_layers - 1)
            layers = (layers..., Dense(hidden_layer_size => hidden_layer_size, activation_function))
        end
        layers = (layers..., Dense(hidden_layer_size => input_size))
        return Chain(layers...)
    end
end

function compatible_nf_model(::C) where {C <: Chain}
    return true
end

"""
$TYPEDEF

A structure containing the general parameters needed to evaluate and train a 
Continuous Normalizing Flow (CNF). Once trained, it can be used a generative 
model.

# Structure Fields
$TYPEDFIELDS
"""
@kwdef struct NormalizingFlow <: AbstractGenerativeModel
    """Neural network parametrizing the velocity field as a function of time."""
    velocity_field::Chain
    """Trained parameters of the model. Users should not use this directly."""
    _ps::Ref{NamedTuple} = Ref{NamedTuple}(NamedTuple())
    """Trained state of the model. Users should not use this directly."""
    _st::Ref{NamedTuple} = Ref{NamedTuple}(NamedTuple())
    
    function NormalizingFlow(velocity_field::Chain, _ps::Ref{<:NamedTuple}, _st::Ref{<:NamedTuple})
        if !compatible_nf_model(velocity_field)
            @error "Incompatible NormalizingFlow architecture!"
            throw(MethodError(NormalizingFlow, (velocity_field, _ps, _st)))
        end

        if isempty(_ps[]) || isempty(_st[])
            _ps_val, _st_val = Lux.setup(Random.default_rng(), (velocity_field = velocity_field,))
            _ps[] = (; model = _ps_val)
            _st[] = (; model = _st_val)
        end

        return new(velocity_field, _ps, _st)
    end
end

"""
    GenerativeModelProtocols.NormalizingFlow(input_size::Int;
        hidden_layers::Int = 5, hidden_layer_size::Int = 32, activation_function::Function = @_nf_default_activation_function)

Convenience constructor that creates a 
`GenerativeModelProtocols.NormalizingFlow` using default velocity field network 
architecture.

# Arguments
 - `input_size::Int`: The dimensionality of the input data.

# Keyword Arguments
 - `hidden_layers::Int`: The number of hidden layers in the velocity field network.
 - `hidden_layer_size::Int`: The size of each hidden layer in the velocity field network.
 - `activation_function::Function`: The activation function used in the velocity field network.
"""
function NormalizingFlow(
    input_size::Int;
    hidden_layers::Int            = 5, 
    hidden_layer_size::Int        = 32, 
    activation_function::Function = @_nf_default_activation_function,
    conditioning_dim              = 0
)
    velocity_field = default_velocity_field(
        input_size,
        conditioning_dim,
        hidden_layers, 
        hidden_layer_size, 
        activation_function
    )

    return NormalizingFlow(;
        velocity_field = velocity_field
    )
end

function load_normalizing_flow_parameters end

macro load_normalizing_flow_parameters(
    saved_model, 
    main_group_name, 
    generative_model_group_name
)
    return :(load_normalizing_flow_parameters($(esc(saved_model)); 
        $(main_group_name = esc(main_group_name)), 
        $(generative_model_group_name = esc(generative_model_group_name))
    ))
end

function NormalizingFlow(
    saved_model::String; 
    main_group_name::String             = @default_main_group_name,
    generative_model_group_name::String = @default_generative_model_group_name
)
    return @load_normalizing_flow_parameters(saved_model, main_group_name, generative_model_group_name)
end

function _default_optimiser(::NormalizingFlow)
    return Adam(; eta = 1.0E-4, beta = (0.95,0.999))
end

function Base.display(model::NormalizingFlow)
    print_padding = @default_print_padding
    println("$(Base.typename(typeof(model)).wrapper):")
    println("velocity_field: ")
    _print_chains(model.velocity_field, print_padding)
end

function _generative_model(::NormalizingFlow)::GenerativeModel
    return normalizing_flow
end

function _train!(
    protocol::GenerativeModelProtocol, 
    model::NormalizingFlow; 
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
    ps = precision(merge(model._ps[], context_encoder._ps[])) |> device
    st = precision(merge(model._st[], context_encoder._st[])) |> device

    n_cond_vars = input_size(context_encoder)
    y_training = protocol.training_data[1:n_cond_vars,:]
    x_training = protocol.training_data[(n_cond_vars+1):end,:]

    training_batches = (T.(y_training), T.(x_training))
    loader = load_data(training_batches, batchsize, shuffle) |> device

    velocity_field = model.velocity_field

    function _nf_train_step!(batch, p_current, s_current, o_current, rng)
        if n_cond_vars == 0
            x = batch[2]
            y = similar(x, T, 0, size(x, 2))
        else
            y, x = batch
        end

        _objective = (p, s, rng) -> begin
            rng_trace = Lux.replicate(rng)
            batch_size = size(x, 2)

            x₁ = x
            x₀ = similar(x₁)
            t = similar(x₁, (1, batch_size))

            randn!(rng_trace, x₀)
            rand!(rng_trace, t)

            xₜ = (one(eltype(x₁)) .- t) .* x₀ .+ t .* x₁
            vₜ = x₁ .- x₀

            y_encoded = ContextEncoders._eval(context_encoder, y, p, s)
            vcat_buffer = precision(vcat(y_encoded, xₜ, t))

            ps_vf = p.model.velocity_field
            st_vf = s.model.velocity_field

            v̂ₜ, st_vf = velocity_field(vcat_buffer, ps_vf, st_vf)

            new_st = (;
                model = (velocity_field = st_vf,),
                context_encoder = s.context_encoder,
            )
            
            return mean(abs2, v̂ₜ - vₜ), new_st, rng_trace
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

    log_trace = Dict{String,Vector}()
    log_trace["Mean MSE"] = zeros(T, epochs)

    opt_state = _initial_step(model, ps, st, optimiser)
    _train_step!, opt_state, rng = _train_step_device_dispatch(device, _nf_train_step!, loader, opt_state)

    if print_log; println("Training Normalizing Flow...") end
    for epoch in 1:epochs
        epoch_loss = T(0.0)

        if (epoch % shuffle_epochs == 0) && shuffle
            loader = load_data(training_batches, batchsize, shuffle) |> device
        end

        for batch in loader
            mse_loss, opt_state, rng = _train_step!(batch, opt_state, rng)
            epoch_loss += mse_loss
        end

        mean_loss = epoch_loss / length(loader)
        log_trace["Mean MSE"][epoch] = mean_loss

        if print_log && (epoch % print_epochs == 0 || epoch == 1)
            loss_tuple = ("Mean MSE Loss", mean_loss)
            _print_trace_iter(epoch, epochs; loss = loss_tuple)
        end
    end
    if print_log; println("Training complete!") end

    trained_ps_model = opt_state.parameters.model |> cpu_device()
    trained_st_model = opt_state.states.model |> cpu_device()

    trained_ps_context_encoder = opt_state.parameters.context_encoder |> cpu_device()
    trained_st_context_encoder = opt_state.states.context_encoder |> cpu_device()

    model._ps[] = (; model = trained_ps_model)
    model._st[] = (; model = trained_st_model)

    protocol.context_encoder._ps[] = (; context_encoder = trained_ps_context_encoder)
    protocol.context_encoder._st[] = (; context_encoder = trained_st_context_encoder)

    return log_trace
end

function _normalizing_flow_ode_solve_forward end
function _normalizing_flow_ode_solve_reverse end

function _input_size(model::NormalizingFlow)::Int
    return _output_size(model.velocity_field)
end

function _output_size(model::NormalizingFlow)::Int
    return _output_size(model.velocity_field)
end

function _conditioned_variables(model::NormalizingFlow)::Int
    return _input_size(model.velocity_field) - _output_size(model) + 1
end

function _latent_size(model::NormalizingFlow)::Int
    return _output_size(model.velocity_field)
end

function _precision(model::NormalizingFlow)
    return eltype(model._ps[].model.velocity_field.layer_1.weight)
end

function _encode(model::NormalizingFlow, y::AbstractMatrix,  x::AbstractMatrix; ode_solver = nothing, t_final::AbstractFloat = 0.0)
    T = _precision(model)
    return _normalizing_flow_ode_solve_reverse(y, x, model, ode_solver, T(t_final))
end

function _encode(model::NormalizingFlow, y::AbstractVector, x::AbstractVector; ode_solver = nothing, t_final::AbstractFloat = 0.0)
    return _encode(model, reshape(y, :, 1), reshape(x, :, 1); ode_solver = ode_solver, t_final = t_final)[:]
end

function _decode(model::NormalizingFlow, y::AbstractMatrix, z::AbstractMatrix; ode_solver = nothing, t_final::AbstractFloat = 1.0)
    T = _precision(model)
    return _normalizing_flow_ode_solve_forward(y, z, model, ode_solver, T(t_final))
end

function _decode(model::NormalizingFlow, y::AbstractVector, z::AbstractVector; ode_solver = nothing, t_final::AbstractFloat = 1.0)
    return _decode(model, reshape(y,:,1), reshape(z,:,1); ode_solver = ode_solver, t_final = t_final)[:]
end

function _sample(model::NormalizingFlow, y::AbstractMatrix, n_samples::Number; ode_solver = nothing)
    x = randn_like([_precision(model).(1.0)], (_latent_size(model), n_samples))
    return _normalizing_flow_ode_solve_forward(y, x, model, ode_solver)
end

function _sample(model::NormalizingFlow, y::AbstractVector; ode_solver = nothing)
    return _sample(model, y, 1; ode_solver = ode_solver)[:]
end
