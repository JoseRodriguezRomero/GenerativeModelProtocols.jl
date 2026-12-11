function _scan(f, state::AbstractArray, scan_input::AbstractArray; input_axis::Int)
    for i in axes(scan_input, input_axis)
        state = f(state, selectdim(scan_input, input_axis, i))
    end
    return state
end

_is_scan_tracing_input(::Any) = false

function _flatten_parameters(parameters)
    pending = Any[parameters]
    flattened = []
    while !isempty(pending)
        value = pop!(pending)
        if value isa NamedTuple
            for child in Iterators.reverse(values(value))
                push!(pending, child)
            end
        else
            push!(flattened, vec(value))
        end
    end
    return vcat(flattened...)
end

function _unflatten_parameters(parameters, packed, offset = Ref(1))
    pending = Any[(parameters, false)]
    unflattened = Any[]
    while !isempty(pending)
        node, expanded = pop!(pending)
        if node isa NamedTuple
            if expanded
                children = Vector{Any}(undef, length(node))
                for i in length(node):-1:1
                    children[i] = pop!(unflattened)
                end
                push!(unflattened, NamedTuple{keys(node)}(Tuple(children)))
            else
                push!(pending, (node, true))
                for child in Iterators.reverse(values(node))
                    push!(pending, (child, false))
                end
            end
        else
            num_parameters = length(node)
            parameter_range = offset[]:(offset[] + num_parameters - 1)
            push!(unflattened, reshape(packed[parameter_range], size(node)))
            offset[] += num_parameters
        end
    end
    return only(unflattened)
end

function _scan_hidden_layers_compatible(layers, params)
    length(layers) > 3 || return false
    for layer in layers
        layer isa Dense || return false
    end

    hidden = 2:(length(layers) - 1)
    for i in hidden
        if !(typeof(layers[i]) === typeof(layers[2]) &&
            layers[i].activation === layers[2].activation &&
            params[i].weight isa AbstractArray &&
            params[i].bias isa AbstractArray &&
            size(params[i].weight) == size(params[2].weight) &&
            size(params[i].bias) == size(params[2].bias))
            return false
        end
    end
    return true
end

function _apply_chain(chain, ps, st, x)
    layers, params, states = Tuple(values(chain.layers)), Tuple(values(ps)), Tuple(values(st))
    _scan_hidden_layers_compatible(layers, params) || return chain(x, ps, st)

    x, _ = layers[1](x, params[1], states[1])
    hidden = 2:(length(layers) - 1)
    inputs = hcat((_flatten_parameters(params[i]) for i in hidden)...)
    x = _scan(
        (x, p) -> first(layers[2](x, _unflatten_parameters(params[2], p), states[2])),
        x,
        inputs;
        input_axis = 2,
    )
    return layers[end](x, params[end], states[end])
end

function _apply_chain_packed(chain, ps, st, x, packed)
    layers, params, states = Tuple(values(chain.layers)), Tuple(values(ps)), Tuple(values(st))
    _scan_hidden_layers_compatible(layers, params) ||
        return chain(x, _unflatten_parameters(ps, packed), st)

    offset = Ref(1)
    first_params = _unflatten_parameters(params[1], packed, offset)
    x, _ = layers[1](x, first_params, states[1])
    hidden = 2:(length(layers) - 1)
    layer_parameter_count = length(_flatten_parameters(params[2]))
    packed_hidden_size = layer_parameter_count * length(hidden)
    scan_input = reshape(
        packed[offset[]:(offset[] + packed_hidden_size - 1)],
        layer_parameter_count,
        length(hidden),
    )
    offset[] += packed_hidden_size
    x = _scan(
        (x, p) -> first(
            layers[2](x, _unflatten_parameters(params[2], p), states[2]),
        ),
        x,
        scan_input;
        input_axis = 2,
    )

    final_params = _unflatten_parameters(params[end], packed, offset)
    return layers[end](x, final_params, states[end])
end
