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

function _onnx_normalizing_flow_solve(model, settings::GenerativeModelProtocols.AbstractONNXODESolver, is_forward::Bool)
    precision = GenerativeModelProtocols._precision(model)
    t0 = precision(0.0)
    t1 = precision(1.0)

    if is_forward
        return _solve(_onnx_normalizing_flow_velocity(model), t0, t1, settings)
    else
        return _solve(_onnx_normalizing_flow_velocity(model), t1, t0, settings)
    end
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

function _save_sample(
    file_name::String,
    protocol::GenerativeModelProtocols.GenerativeModelProtocol,
    model::GenerativeModelProtocols.NormalizingFlow;
    ode_solver::GenerativeModelProtocols.AbstractONNXODESolver = ONNXTsit5(default_steps))

    precision = GenerativeModelProtocols._precision(model)

    f(n_samples) = begin
        latent_size = GenerativeModelProtocols.latent_size(protocol)
        x₀ = randn(ONNXExport.ProbeRNG(), precision, latent_size, n_samples[])
        x₁ = _onnx_normalizing_flow_solve(model, ode_solver, true)(x₀)
        return _onnx_unscale_and_unshift(protocol, x₁)
    end

    ONNXExport.save(
        file_name,
        f,
        ONNXExport.ArraySpec(Int64; name = "n_samples");
        output_names = ("synthetic_data",),
    )
end

function _save_encode(
    file_name::String,
    protocol::GenerativeModelProtocols.GenerativeModelProtocol,
    model::GenerativeModelProtocols.NormalizingFlow;
    ode_solver::GenerativeModelProtocols.AbstractONNXODESolver = ONNXTsit5(default_steps))

    precision = GenerativeModelProtocols._precision(model)
    solve = _onnx_normalizing_flow_solve(model, ode_solver, false)
    f(decoded_data) = solve(_onnx_shift_and_scale(protocol, decoded_data))

    input_size = GenerativeModelProtocols.input_size(protocol)
    ONNXExport.save(
        file_name,
        f,
        ONNXExport.ArraySpec(precision, input_size, :A; name = "decoded_data");
        output_names = ("encoded_data",),
    )
end

function _save_decode(
    file_name::String,
    protocol::GenerativeModelProtocols.GenerativeModelProtocol,
    model::GenerativeModelProtocols.NormalizingFlow;
    ode_solver::GenerativeModelProtocols.AbstractONNXODESolver = ONNXTsit5(default_steps))

    precision = GenerativeModelProtocols._precision(model)
    solve = _onnx_normalizing_flow_solve(model, ode_solver, true)
    f(encoded_data) = _onnx_unscale_and_unshift(protocol, solve(encoded_data))

    latent_size = GenerativeModelProtocols.latent_size(protocol)
    ONNXExport.save(
        file_name,
        f,
        ONNXExport.ArraySpec(precision, latent_size, :A; name = "encoded_data");
        output_names = ("decoded_data",),
    )
end
