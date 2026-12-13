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

function _onnx_normalizing_flow_solve(model, settings::GenerativeModelProtocols.AbstractONNXODESolver)
    precision = GenerativeModelProtocols._precision(model)
    solver = Base.typename(typeof(settings)).wrapper

    precision_settings = solver{precision}(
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
