macro _nf_default_activation_function()
    return swish
end

function default_velocity_field(input_size::Int,
    hidden_layers::Int, hidden_layer_size::Int, activation_function::Function)

    if hidden_layers == 0
        return Chain(Dense((input_size + 1) => input_size))
    else
        layers = (Dense((input_size + 1) => hidden_layer_size, activation_function),)
        for _ in 1:(hidden_layers - 1)
            layers = (layers..., Dense(hidden_layer_size => hidden_layer_size, activation_function))
        end
        layers = (layers..., Dense(hidden_layer_size => input_size))
        return Chain(layers...)
    end
end

function compatible_nf_model(velocity_field::C) where {C <: Chain}
    if _output_size(velocity_field) != (_input_size(velocity_field) - 1)
        @error "Output size of velocity field must be input size - 1."
        return false
    end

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
            _ps[] = _ps_val
            _st[] = _st_val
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
function NormalizingFlow(input_size::Int;
    hidden_layers::Int = 5, hidden_layer_size::Int = 32, activation_function::Function = @_nf_default_activation_function)
    return NormalizingFlow(;
        velocity_field = default_velocity_field(input_size, hidden_layers, hidden_layer_size, activation_function)
    )
end

function load_normalizing_flow_parameters end

macro load_normalizing_flow_parameters(saved_model, main_group_name, generative_model_group_name)
    return :(load_normalizing_flow_parameters($(esc(saved_model)); 
        $(main_group_name = esc(main_group_name)), 
        $(generative_model_group_name = esc(generative_model_group_name))
    ))
end

function NormalizingFlow(saved_model::String; 
    main_group_name::String = @default_main_group_name,
    generative_model_group_name::String = @default_generative_model_group_name)

    return @load_normalizing_flow_parameters(saved_model, main_group_name, generative_model_group_name)
end

function _default_optimiser(::NormalizingFlow)
    return Adam(; eta = 1.0E-4, beta = (0.95,0.999))
end

function Base.display(model::NormalizingFlow)
    print_padding = @_default_print_padding
    println("$(Base.typename(typeof(model)).wrapper):")
    println("velocity_field: ")
    _print_chains(model.velocity_field, print_padding)
end

function _generative_model(::NormalizingFlow)::GenerativeModel
    return normalizing_flow
end

function _train!(protocol::GenerativeModelProtocol, model::NormalizingFlow; 
    print_log::Bool, epochs::Int, print_epochs::Int, batchsize::Int, shuffle::Bool,
    shuffle_epochs::Int, optimiser::AbstractRule, device::MLDataDevices.AbstractDevice, 
    precision::Function)

    loader = load_data(precision(protocol.training_data), batchsize, shuffle) |> device

    ps = precision(model._ps[]) |> device
    st = precision(model._st[]) |> device

    FP = eltype(protocol.training_data)

    velocity_field = model.velocity_field

    function _nf_train_step!(x, p_current, s_current, o_current, rng)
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

            vcat_buffer = precision(vcat(xₜ, t))

            ps_vf = p.velocity_field
            st_vf = s.velocity_field

            v̂ₜ, st_vf = velocity_field(vcat_buffer, ps_vf, st_vf)
            
            return mean(abs2, v̂ₜ - vₜ), (velocity_field = st_vf,), rng_trace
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
    log_trace["Mean MSE"] = zeros(FP, epochs)

    opt_state = _initial_step(model, ps, st, optimiser)
    _train_step!, opt_state, rng = _train_step_device_dispatch(device, _nf_train_step!, loader, opt_state)

    if print_log; println("Training Normalizing Flow...") end
    for epoch in 1:epochs
        epoch_loss = FP(0.0)

        if (epoch % shuffle_epochs == 0) && shuffle
            loader = load_data(precision(protocol.training_data), batchsize, shuffle) |> device
        end

        for x_batch in loader
            mse_loss, opt_state, rng = _train_step!(x_batch, opt_state, rng)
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

    model._ps[] = opt_state.parameters |> cpu_device()
    model._st[] = opt_state.states |> cpu_device()

    return log_trace
end

function _normalizing_flow_ode_solve_forward end
function _normalizing_flow_ode_solve_reverse end

function _input_size(model::NormalizingFlow)::Int
    return _output_size(model.velocity_field)
end

function _latent_size(model::NormalizingFlow)::Int
    return _output_size(model.velocity_field)
end

function _precision(model::NormalizingFlow)
    return eltype(model._ps[].velocity_field.layer_1.weight)
end

function _encode(model::NormalizingFlow, x::AbstractMatrix; ode_solver = nothing, t_final::AbstractFloat = 0.0)
    T = _precision(model)
    return _normalizing_flow_ode_solve_reverse(x, model, ode_solver, T(t_final))
end

function _encode(model::NormalizingFlow, x::AbstractVector; ode_solver = nothing, t_final::AbstractFloat = 0.0)
    return _encode(model, reshape(x, :, 1); ode_solver = ode_solver, t_final = t_final)[:]
end

function _decode(model::NormalizingFlow, z::AbstractMatrix; ode_solver = nothing, t_final::AbstractFloat = 1.0)
    T = _precision(model)
    return _normalizing_flow_ode_solve_forward(z, model, ode_solver, T(t_final))
end

function _decode(model::NormalizingFlow, z::AbstractVector; ode_solver = nothing, t_final::AbstractFloat = 1.0)
    return _decode(model, reshape(z,:,1); ode_solver = ode_solver, t_final = t_final)[:]
end

function _sample(model::NormalizingFlow, n_samples::Number; ode_solver = nothing)
    x₀ = randn_like([_precision(model).(1.0)], (_latent_size(model), n_samples))
    return _normalizing_flow_ode_solve_forward(x₀, model, ode_solver)
end

function _sample(model::NormalizingFlow; ode_solver = nothing)
    return _sample(model, 1; ode_solver = ode_solver)[:]
end
