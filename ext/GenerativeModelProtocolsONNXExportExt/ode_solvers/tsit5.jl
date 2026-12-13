"""
$TYPEDEF

A structure containing the parameters to be used for Tsitouras's explicit 5(4)
Runge-Kutta method in the exported `NormalizingFlow` to the ONNX format.

Load `ONNXExport` to use this structure.

# Structure Fields
$TYPEDFIELDS
"""
struct ONNXTsit5{F<:AbstractFloat} <: GenerativeModelProtocols.AbstractONNXODESolver
    """Initial integration time."""
    t0::F
    """Final integration time."""
    t1::F
    """Fixed number of integration steps."""
    t_steps::Int
end

const default_steps = 25

const _TSIT5_TABLEAU = (
    c = (0.161, 0.327, 0.9, 0.9800255409045097, 1.0),
    a = (
        (-0.008480655492356989, 0.335480655492357),
        (2.8971530571054935, -6.359448489975075, 4.362295432869581),
        (5.325864828439257, -11.748883564062828, 7.4955393428898365, -0.09249506636175525),
        (5.86145544294642, -12.92096931784711, 8.159367898576159, -0.071584973281401, -0.028269050394068383),
    ),
    b = (0.09646076681806523, 0.01, 0.4798896504144996, 1.379008574103742, -3.290069515436081, 2.324710524099774),
)

function ONNXTsit5(; t0::AbstractFloat = 0.0f0, t1::AbstractFloat = 1.0f0, t_steps::Int = default_steps)
    t_steps > 0 || throw(ArgumentError("t_steps must be positive"))
    T = promote_type(typeof(t0), typeof(t1))
    return ONNXTsit5{T}(T(t0), T(t1), t_steps)
end

function ONNXTsit5{F}(; t0::AbstractFloat = F(0.0), t1::AbstractFloat = F(1.0), t_steps::Int = default_steps) where {F<:AbstractFloat}
    t_steps > 0 || throw(ArgumentError("t_steps must be positive"))
    return ONNXTsit5{F}(F(t0), F(t1), t_steps)
end

function GenerativeModelProtocols.ONNXTsit5(; t0::AbstractFloat = 0.0f0, t1::AbstractFloat = 1.0f0, t_steps::Int = default_steps)
    return ONNXTsit5(; t0 = t0, t1 = t1, t_steps = t_steps)
end

function _solve(f, settings::ONNXTsit5)
    settings.t_steps > 0 || throw(ArgumentError("t_steps must be positive"))

    t0, t1 = settings.t0, settings.t1
    dt = (t1 - t0) / settings.t_steps
    F = typeof(dt)

    c₂, c₃, c₄, c₅, c₆ = map(F, _TSIT5_TABLEAU.c)
    a₃₁, a₃₂ = map(F, _TSIT5_TABLEAU.a[1])
    a₄₁, a₄₂, a₄₃ = map(F, _TSIT5_TABLEAU.a[2])
    a₅₁, a₅₂, a₅₃, a₅₄ = map(F, _TSIT5_TABLEAU.a[3])
    a₆₁, a₆₂, a₆₃, a₆₄, a₆₅ = map(F, _TSIT5_TABLEAU.a[4])
    b₁, b₂, b₃, b₄, b₅, b₆ = map(F, _TSIT5_TABLEAU.b)

    function solve(u)
        times = t0 .+ (0:(settings.t_steps - 1)) .* dt
        return GenerativeModelProtocols._scan(u, times; input_axis = 1) do state, t
            k₁ = f(state, t)
            k₂ = f(state + (c₂ * dt) * k₁, t .+ c₂ * dt)
            k₃ = f(state + dt * (a₃₁ * k₁ + a₃₂ * k₂), t .+ c₃ * dt)
            k₄ = f(state + dt * (a₄₁ * k₁ + a₄₂ * k₂ + a₄₃ * k₃), t .+ c₄ * dt)
            k₅ = f(state + dt * (a₅₁ * k₁ + a₅₂ * k₂ + a₅₃ * k₃ + a₅₄ * k₄), t .+ c₅ * dt)
            k₆ = f(state + dt * (a₆₁ * k₁ + a₆₂ * k₂ + a₆₃ * k₃ + a₆₄ * k₄ + a₆₅ * k₅), t .+ c₆ * dt)

            return state + dt * (b₁ * k₁ + b₂ * k₂ + b₃ * k₃ + b₄ * k₄ + b₅ * k₅ + b₆ * k₆)
        end
    end

    return solve
end
