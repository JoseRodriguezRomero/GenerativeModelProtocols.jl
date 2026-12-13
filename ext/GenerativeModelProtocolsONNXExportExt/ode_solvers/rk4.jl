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
