"""
$TYPEDEF

A structure containing the Euler's method parameters to be used in the exported
`NormalizingFlow` to the ONNX format.

Load `ONNXExport` to use this structure.

# Structure Fields
$TYPEDFIELDS
"""
struct ONNXEuler <: GenerativeModelProtocols.AbstractONNXODESolver
    """Fixed number of integration steps."""
    t_steps::Int

    function ONNXEuler(t_steps::Int)
        t_steps > 0 || throw(ArgumentError("t_steps must be positive"))
        return new(t_steps)
    end
end

const default_euler_steps = 25

function ONNXEuler(; t_steps::Int = default_euler_steps)
    return ONNXEuler(t_steps)
end

function GenerativeModelProtocols.ONNXEuler(t_steps::Int = default_euler_steps)
    return ONNXEuler(; t_steps = t_steps)
end

function _solve(f, t0::F, t1::F, settings::ONNXEuler) where {F<:AbstractFloat}
    settings.t_steps > 0 || throw(ArgumentError("t_steps must be positive"))
    dt = (t1 - t0) / settings.t_steps

    function solve(u)
        times = t0 .+ (0:(settings.t_steps - 1)) .* dt
        return GenerativeModelProtocols._scan(u, times; input_axis = 1) do state, t
            return state + dt * f(state, t)
        end
    end

    return solve
end
