function _scan(f, state::AbstractArray, scan_input::AbstractArray; input_axis::Int)
    for i in axes(scan_input, input_axis)
        state = f(state, selectdim(scan_input, input_axis, i))
    end
    return state
end

_is_scan_tracing_input(::Any) = false

function _apply_chain(chain, ps, st, x)
    layers, params, states = Tuple(values(chain.layers)), Tuple(values(ps)), Tuple(values(st))
    _vae_scan_hidden_layers_compatible(layers, params) || return chain(x, ps, st)

    x, _ = layers[1](x, params[1], states[1])
    hidden = 2:(length(layers) - 1)
    inputs = hcat((_vae_flatten_parameters(params[i]) for i in hidden)...)
    x = _scan(
        (x, p) -> first(layers[2](x, _vae_unflatten_parameters(params[2], p), states[2])),
        x,
        inputs;
        input_axis = 2,
    )
    return layers[end](x, params[end], states[end])
end

function _apply_chain_packed(chain, ps, st, x, packed)
    layers, params, states = Tuple(values(chain.layers)), Tuple(values(ps)), Tuple(values(st))
    _vae_scan_hidden_layers_compatible(layers, params) ||
        return chain(x, _vae_unflatten_parameters(ps, packed), st)

    offset = Ref(1)
    first_params = _vae_unflatten_parameters(params[1], packed, offset)
    x, _ = layers[1](x, first_params, states[1])
    hidden = 2:(length(layers) - 1)
    layer_parameter_count = length(_vae_flatten_parameters(params[2]))
    packed_hidden_size = layer_parameter_count * length(hidden)
    scan_input = reshape(
        packed[offset[]:(offset[] + packed_hidden_size - 1)],
        layer_parameter_count,
        length(hidden),
    )
    offset[] += packed_hidden_size
    x = _scan(
        (x, p) -> first(
            layers[2](x, _vae_unflatten_parameters(params[2], p), states[2]),
        ),
        x,
        scan_input;
        input_axis = 2,
    )

    final_params = _vae_unflatten_parameters(params[end], packed, offset)
    return layers[end](x, final_params, states[end])
end
