"""
$TYPEDEF

A structure containing the Heun's method parameters to be used in the exported
`NormalizingFlow` to the ONNX format.

Load `ONNXExport` to use this structure.

# Structure Fields
$TYPEDFIELDS
"""
struct ONNXHeun <: GenerativeModelProtocols.AbstractONNXODESolver
    """Fixed number of integration steps."""
    t_steps::Int

    function ONNXHeun(t_steps::Int)
        t_steps > 0 || throw(ArgumentError("t_steps must be positive"))
        return new(t_steps)
    end
end

const default_heun_steps = 25

function ONNXHeun(; t_steps::Int = default_heun_steps)
    return ONNXHeun(t_steps)
end

function GenerativeModelProtocols.ONNXHeun(t_steps::Int = default_heun_steps)
    return ONNXHeun(; t_steps = t_steps)
end

function _solve(f, t0::F, t1::F, settings::ONNXHeun) where {F<:AbstractFloat}
    settings.t_steps > 0 || throw(ArgumentError("t_steps must be positive"))
    dt = (t1 - t0) / settings.t_steps

    function solve(u)
        times = t0 .+ (0:(settings.t_steps - 1)) .* dt
        return GenerativeModelProtocols._scan(u, times; input_axis = 1) do state, t
            k₁ = f(state, t)
            k₂ = f(state + dt * k₁, t .+ dt)

            return state + (dt / 2) * (k₁ + k₂)
        end
    end

    return solve
end
