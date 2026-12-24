macro _default_ode_solver()
    return DifferentialEquations.Tsit5()
end

function _normalizing_flow_ode_solve(y::AbstractArray, x₀::AbstractArray, tspan, model, ode_solver)
    if isnothing(ode_solver)
        ode_solver = @_default_ode_solver
    end

    ps = model._ps[].model.velocity_field
    st = model._st[].model.velocity_field
    velocity_field(yx) = first(model.velocity_field(yx, ps, st))

    function _ode_problem!(du, u, _, t)
        t_vec = fill(t, 1, size(u, 2))
        du .= velocity_field(vcat(y, u, t_vec))
    end

    prob = ODEProblem(_ode_problem!, x₀, tspan)
    sol = solve(prob, ode_solver)

    return sol(tspan[end])
end

function GenerativeModelProtocols._normalizing_flow_ode_solve_forward(y::AbstractArray, x₀::AbstractArray, model, ode_solver, t_final::AbstractFloat = 1.0)
    T = eltype(x₀)
    tspan = (T(0.0), T(t_final))

    return _normalizing_flow_ode_solve(y, x₀, tspan, model, ode_solver)
end

function GenerativeModelProtocols._normalizing_flow_ode_solve_reverse(y::AbstractArray, x₁::AbstractArray, model, ode_solver, t_final::AbstractFloat = 0.0)
    T = eltype(x₁)
    tspan = (T(1.0), T(t_final))

    return _normalizing_flow_ode_solve(y, x₁, tspan, model, ode_solver)
end

