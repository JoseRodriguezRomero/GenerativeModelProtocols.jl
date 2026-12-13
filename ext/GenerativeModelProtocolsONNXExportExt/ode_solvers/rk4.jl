"""
$TYPEDEF

A structure containing the fourth order Runge-Kutta parameters to be used in
the exported `NormalizingFlow` to the ONNX format.

Load `ONNXExport` to use this structure.

# Structure Fields
$TYPEDFIELDS
"""
struct ONNXRK4 <: GenerativeModelProtocols.AbstractONNXODESolver
    """Fixed number of integration steps."""
    t_steps::Int

    function ONNXRK4(t_steps::Int)
        t_steps > 0 || throw(ArgumentError("t_steps must be positive"))
        return new(t_steps)
    end
end

const default_steps = 25

function ONNXRK4(; t_steps::Int = default_steps)
    return ONNXRK4(t_steps)
end

function GenerativeModelProtocols.ONNXRK4(t_steps::Int = default_steps)
    return ONNXRK4(; t_steps = t_steps)
end

function _solve(f, t0::F, t1::F, settings::ONNXRK4) where {F<:AbstractFloat}
    settings.t_steps > 0 || throw(ArgumentError("t_steps must be positive"))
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
