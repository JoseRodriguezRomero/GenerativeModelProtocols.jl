using DocStringExtensions

"""
$TYPEDEF

A structure containing the fourth order Runge-Kutta parameters to be used in
the exported `NormalizingFlow` to the ONNX format.

Load `ONNXExport` to use this structure.

# Structure Fields
$TYPEDFIELDS
"""
struct ONNXRK4{F<:AbstractFloat} <: GenerativeModelProtocols.AbstractONNXODESolver
    """Initial integration time."""
    t0::F
    """Final integration time."""
    t1::F
    """Fixed number of integration steps."""
    t_steps::Int
end

const default_steps = 25

function ONNXRK4(; t0::AbstractFloat = 0.0f0, t1::AbstractFloat = 1.0f0, t_steps::Int = default_steps)
    t_steps > 0 || throw(ArgumentError("t_steps must be positive"))
    T = promote_type(typeof(t0), typeof(t1))
    return ONNXRK4{T}(T(t0), T(t1), t_steps)
end

function ONNXRK4{F}(; t0::AbstractFloat = F(0.0), t1::AbstractFloat = F(1.0), t_steps::Int = default_steps) where {F<:AbstractFloat}
    t_steps > 0 || throw(ArgumentError("t_steps must be positive"))
    return ONNXRK4{F}(F(t0), F(t1), t_steps)
end

function GenerativeModelProtocols.ONNXRK4(; t0::AbstractFloat = 0.0f0, t1::AbstractFloat = 1.0f0, t_steps::Int = default_steps)
    return ONNXRK4(; t0 = t0, t1 = t1, t_steps = t_steps)
end

function _solve(f, settings::ONNXRK4)
    settings.t_steps > 0 || throw(ArgumentError("t_steps must be positive"))

    t0, t1 = settings.t0, settings.t1
    dt = (t1 - t0) / settings.t_steps

    function solve(u)
        times = t0 .+ (0:(settings.t_steps - 1)) .* dt
        return GenerativeModelProtocols._scan(u, times; input_axis = 1) do state, t
            k1 = f(state, t)
            k2 = f(state + (dt / 2) * k1, t .+ dt / 2)
            k3 = f(state + (dt / 2) * k2, t .+ dt / 2)
            k4 = f(state + dt * k3, t .+ dt)

            return state + (dt / 6) * (k1 + 2k2 + 2k3 + k4)
        end
    end

    return solve
end

function _onnx_normalizing_flow_velocity(model)
    ps = model._ps[].velocity_field
    st = model._st[].velocity_field

    return function (u, t)
        if ndims(u) == 1
            t_vec = fill(t, 1)
        else
            t_vec = u[1:1, :] .* zero(t) .+ t
        end

        velocity_input = vcat(u, t_vec)
        velocity, _ = GenerativeModelProtocols._apply_chain(
            model.velocity_field,
            ps,
            st,
            velocity_input,
        )
        return velocity
    end
end

function _onnx_normalizing_flow_solve(model, settings::ONNXRK4)
    precision = GenerativeModelProtocols._precision(model)
    precision_settings = ONNXRK4{precision}(
        precision(settings.t0),
        precision(settings.t1),
        settings.t_steps,
    )
    return _solve(_onnx_normalizing_flow_velocity(model), precision_settings)
end

function _onnx_shift_and_scale(protocol, x)
    T = GenerativeModelProtocols._precision(protocol)
    result = T.(x)
    if !any(protocol.normalize_data)
        return result
    end

    shifts = T[protocol.normalize_data[i] ? protocol.mean_training_data[i] : zero(T) for i in eachindex(protocol.normalize_data)]
    scales = T[protocol.normalize_data[i] ? sqrt(protocol.var_training_data[i]) : one(T) for i in eachindex(protocol.normalize_data)]

    if ndims(result) == 1
        return (result .- shifts) ./ scales
    end

    return (result .- reshape(shifts, :, 1)) ./ reshape(scales, :, 1)
end

function _onnx_unscale_and_unshift(protocol, x)
    T = GenerativeModelProtocols._precision(protocol)
    result = T.(x)
    if !any(protocol.normalize_data)
        return result
    end

    shifts = T[protocol.normalize_data[i] ? protocol.mean_training_data[i] : zero(T) for i in eachindex(protocol.normalize_data)]
    scales = T[protocol.normalize_data[i] ? sqrt(protocol.var_training_data[i]) : one(T) for i in eachindex(protocol.normalize_data)]

    if ndims(result) == 1
        return result .* scales .+ shifts
    end

    return result .* reshape(scales, :, 1) .+ reshape(shifts, :, 1)
end

function _save(
    file_name::String,
    protocol::GenerativeModelProtocols.GenerativeModelProtocol,
    model::GenerativeModelProtocols.NormalizingFlow;
    ode_solver::GenerativeModelProtocols.AbstractONNXODESolver = ONNXRK4{GenerativeModelProtocols._precision(protocol)}(0, 1, default_steps))

    precision = GenerativeModelProtocols._precision(model)

    f(n) = begin
        n_samples = n[1]
        latent_size = GenerativeModelProtocols.latent_size(protocol)
        x₀ = MLUtils.randn_like(n, precision, (latent_size, n_samples))
        x₁ = _onnx_normalizing_flow_solve(model, ode_solver)(x₀)
        return _onnx_unscale_and_unshift(protocol, x₁)
    end

    ONNXExport.save(file_name, f, ONNXExport.TypeInfo(Int64, 1, 1))
end

function _save_encode(
    file_name::String,
    protocol::GenerativeModelProtocols.GenerativeModelProtocol,
    model::GenerativeModelProtocols.NormalizingFlow;
    ode_solver::GenerativeModelProtocols.AbstractONNXODESolver = ONNXRK4{GenerativeModelProtocols._precision(protocol)}(1, 0, default_steps))

    precision = GenerativeModelProtocols._precision(model)
    solve = _onnx_normalizing_flow_solve(model, ode_solver)
    f(x) = solve(_onnx_shift_and_scale(protocol, x))

    input_size = GenerativeModelProtocols.input_size(protocol)
    ONNXExport.save(file_name, f, ONNXExport.TypeInfo(precision, input_size, :A))
end

function _save_decode(
    file_name::String,
    protocol::GenerativeModelProtocols.GenerativeModelProtocol,
    model::GenerativeModelProtocols.NormalizingFlow;
    ode_solver::GenerativeModelProtocols.AbstractONNXODESolver = ONNXRK4{GenerativeModelProtocols._precision(protocol)}(0, 1, default_steps))

    precision = GenerativeModelProtocols._precision(model)
    solve = _onnx_normalizing_flow_solve(model, ode_solver)
    f(z) = _onnx_unscale_and_unshift(protocol, solve(z))

    latent_size = GenerativeModelProtocols.latent_size(protocol)
    ONNXExport.save(file_name, f, ONNXExport.TypeInfo(precision, latent_size, :A))
end
