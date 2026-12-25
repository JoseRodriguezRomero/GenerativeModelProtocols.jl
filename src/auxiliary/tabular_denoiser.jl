macro tabular_denoiser_default_max_period()
    return 10000.0
end

function default_time_embedding_mlp_tabular_denoiser(
    T::Int,
    conditioning_dim::Int,
    hidden_layers::Int, 
    hidden_layer_size::Int, 
    activation_function::Function
)
    layers = (Dense((T + conditioning_dim) => hidden_layer_size, activation_function),)
    for _ in 1:(hidden_layers - 1)
        layers = (layers..., Dense(hidden_layer_size => hidden_layer_size, activation_function))
    end
    layers = (layers..., Dense(hidden_layer_size => hidden_layer_size))
    return Chain(layers...)
end

function compatible_tabular_denoiser(
    T::Int, 
    time_embedding_mlp::Chain, 
    input_projection::Dense, 
    residual_layers::NamedTuple{LayerNames, <:Tuple{Vararg{Dense}}},
    time_projection_layers::NamedTuple{LayerNames, <:Tuple{Vararg{Dense}}}, 
    output_projection::Dense,
    max_period::AbstractFloat
    ) where {LayerNames}

    if max_period ≤ 0
        return false
    end

    # diff1, diff2 and diff3 must be equal to the number of conditioning variables
    diff1 = _input_size(input_projection) - _output_size(output_projection)
    diff2 = _input_size(output_projection) - _output_size(input_projection)
    diff3 = _input_size(time_embedding_mlp) - T

    if diff1 != diff2 || diff1 != diff3
        @show diff1 diff2 (diff1 - diff2)
        return false
    end

    if length(residual_layers) != length(time_projection_layers)
        return false
    end

    hidden_layer_size = _output_size(input_projection)

    function check_hidden_layers(layers)
        for layer in layers
            if _input_size(layer) - hidden_layer_size != diff1
                return false
            end
            
            if _output_size(layer) != hidden_layer_size
                return false
            end
        end

        return true
    end

    if !check_hidden_layers(residual_layers)
        return false
    end

    if !check_hidden_layers(time_projection_layers)
        return false
    end
    
    return true
end

@compat public TabularDenoiser

"""
$TYPEDEF

A time-conditioned residual neural network for vector-based diffusion 
models.

# Structure Fields
$TYPEDFIELDS
"""
@kwdef struct TabularDenoiser{LayerNames}
    """Total number of discrete time steps in the forward noising process and reverse denoising timeline."""
    T::Int
    """Multi-layer perceptron that maps static sinusoidal time frequencies into a globally shared learned temporal context vector."""
    time_embedding_mlp::Chain
    """Entry layer that projects the raw noisy input data vector into the initial hidden feature state."""
    input_projection::Dense
    """Tuple of sequential dense layers that transform hidden features inside the recurrent residual block loop."""
    residual_layers::NamedTuple{LayerNames, <:Tuple{Vararg{Dense}}}
    """Tuple of dense layers that map the shared temporal context into a dynamic additive bias shift inside the recurrent residual block loop."""
    time_projection_layers::NamedTuple{LayerNames, <:Tuple{Vararg{Dense}}}
    """Exit layer that projects final hidden features out of the residual block loop back to the original data dimensions to output the noise prediction."""
    output_projection::Dense
    """Constant that sets the maximum periodic scale for the base sinusoidal time step calculation."""
    max_period::AbstractFloat = @tabular_denoiser_default_max_period
    """Trained parameters of the tabular denoiser. Users should not use directly use this."""
    _ps::Ref{<:NamedTuple} = Ref{NamedTuple}(NamedTuple())
    """Trained state of the tabular denoiser. Users should not use directly use this."""
    _st::Ref{<:NamedTuple} = Ref{NamedTuple}(NamedTuple())

    function TabularDenoiser(
    T::Int, 
    time_embedding_mlp::Chain, 
    input_projection::Dense, 
    residual_layers::NamedTuple{LayerNames, <:Tuple{Vararg{Dense}}},
    time_projection_layers::NamedTuple{LayerNames, <:Tuple{Vararg{Dense}}}, 
    output_projection::Dense,
    max_period::AbstractFloat,
    _ps::Ref{<:NamedTuple},
    _st::Ref{<:NamedTuple}
    ) where LayerNames

        if !compatible_tabular_denoiser(
            T, 
            time_embedding_mlp, 
            input_projection, 
            residual_layers, 
            time_projection_layers, 
            output_projection, 
            max_period
        )
            @error "Incompatible TabularDenoiser architecture!"
            throw(MethodError(
                TabularDenoiser, 
                (
                    T, 
                    time_embedding_mlp, 
                    input_projection, 
                    residual_layers, 
                    time_projection_layers, 
                    output_projection, 
                    max_period
                ))
            )
        end

        if isempty(_ps[]) || isempty(_st[])
            _ps_val, _st_val = Lux.setup(Random.default_rng(), 
            (
                time_embedding_mlp     = time_embedding_mlp, 
                input_projection       = input_projection, 
                residual_layers        = residual_layers,
                time_projection_layers = time_projection_layers,
                output_projection      = output_projection
            ))

            _ps[] = _ps_val
            _st[] = _st_val
        end

        return new{LayerNames}(
            T, 
            time_embedding_mlp, 
            input_projection, 
            residual_layers, 
            time_projection_layers, 
            output_projection, 
            max_period, 
            _ps, 
            _st
        )
    end
end

TabularDenoiser{LayerNames}(args...; kwargs...) where LayerNames = TabularDenoiser(args...; kwargs...)

"""
    GenerativeModelProtocols.TabularDenoiser(num_inputs::Int; 
        hidden_layer_size::Int = 64, T::Int = 32, activation_function::Function = relu, 
        max_period::Float64 = 10000.0)

Convenience constructor to create a default `TabularDenoiser` that matches the
number of inputs specified by `num_inputs`.

# Arguments
 - `num_inputs::Int`: The dimensionality of the input data.

# Keyword Arguments
 - `T::Int`: The number of time steps.
 - `res_net_layers::Int`: The number of residual layers.
 - `hidden_layers::Int`: The number of hidden layers in the time embedding MLP.
 - `hidden_layer_size::Int`: The size of the hidden layers.
 - `activation_function::Function`: The activation function to use.
 - `max_period::Float64`: The maximum period for the time embedding.
 - `conditioning_dim::Int`: The number of conditioning variables.
"""
function TabularDenoiser(
    num_inputs::Int;
    T::Int                        = 32,
    res_net_layers::Int           = 3,
    hidden_layers::Int            = 5,
    hidden_layer_size::Int        = 32,
    activation_function::Function = swish,
    max_period::AbstractFloat     = @tabular_denoiser_default_max_period,
    conditioning_dim::Int         = 0
)
    function dense(
        in_size::Int,
        conditioning_dim::Int,
        out_size::Int, 
        activation::Function = identity
    )
        return Dense(
            (in_size + conditioning_dim) => out_size, 
            activation; 
            init_weight = Lux.kaiming_uniform, 
            init_bias = Lux.zeros32
        )
    end

    time_embedding_mlp = default_time_embedding_mlp_tabular_denoiser(
        T, 
        conditioning_dim, 
        hidden_layers, 
        hidden_layer_size, 
        activation_function
    )

    input_projection = dense(
        num_inputs, 
        conditioning_dim, 
        hidden_layer_size, 
        activation_function
    )

    residual_layers = (
        dense(
            hidden_layer_size, 
            conditioning_dim, 
            hidden_layer_size, 
            activation_function
        ),
    )

    time_projection_layers = (
        dense(
            hidden_layer_size, 
            conditioning_dim, 
            hidden_layer_size, 
            activation_function
        ),
    )

    for _ in 1:(res_net_layers - 1)
        residual_layers = (
            residual_layers..., 
            dense(
                hidden_layer_size, 
                conditioning_dim, 
                hidden_layer_size, 
                activation_function
            )
        )

        time_projection_layers = (
            time_projection_layers..., 
            dense(
                hidden_layer_size, 
                conditioning_dim, 
                hidden_layer_size, 
                activation_function
            )
        )
    end

    output_projection = dense(hidden_layer_size, conditioning_dim, num_inputs)

    return TabularDenoiser(;
        T                      = T,
        time_embedding_mlp     = time_embedding_mlp,
        input_projection       = input_projection,
        residual_layers        = _named_tuples_from_tuple(residual_layers, "layer"),
        time_projection_layers = _named_tuples_from_tuple(time_projection_layers, "layer"),
        output_projection      = output_projection,
        max_period             = max_period
    )
end

function _input_size(tabular_denoiser::TabularDenoiser)
    return _input_size(tabular_denoiser.input_projection)
end

function _output_size(tabular_denoiser::TabularDenoiser)
    return _output_size(tabular_denoiser.output_projection)
end

function load_tabular_denoiser_parameters end

macro default_tabular_denoiser_group_name()
    return "tabular_denoiser"
end

macro load_tabular_denoiser_parameters(
    saved_model, 
    main_group_name, 
    generative_model_group_name, 
    tabular_denoiser_group_name
)
    return :(load_tabular_denoiser_parameters($(esc(saved_model)); 
        $(main_group_name = esc(main_group_name)), 
        $(generative_model_group_name = esc(generative_model_group_name)),
        $(tabular_denoiser_group_name = esc(tabular_denoiser_group_name))
    ))
end

function TabularDenoiser(
    saved_model::String; 
    main_group_name::String = @default_main_group_name,
    generative_model_group_name::String = @default_generative_model_group_name,
    tabular_denoiser_group_name::String = @default_tabular_denoiser_group_name
)
    return @load_tabular_denoiser_parameters(
        saved_model, 
        main_group_name, 
        generative_model_group_name, 
        tabular_denoiser_group_name
    )
end

function Base.display(denoiser_model::TabularDenoiser)
    println("$(Base.typename(typeof(denoiser_model)).wrapper):")
    println("T                 = $(denoiser_model.T)")
    println("max_period        = $(denoiser_model.max_period)")
    
    print("input_projection  = ")
    println(denoiser_model.input_projection)

    print("output_projection = ")
    println(denoiser_model.output_projection)
    println("")

    println("time_embedding_mlp:")
    _print_chains(denoiser_model.time_embedding_mlp)
    println("")

    println("residual_layers:")
    _print_layers(denoiser_model.residual_layers)
    println("")

    println("time_projection_layers:")
    _print_layers(denoiser_model.time_projection_layers)
    println("")
end

function compute_sinusoidal_frequencies(t, T::Int, max_period::AbstractFloat)
    half_dim = ceil(Int, T / 2.0)
    scale = log(max_period) / (half_dim - 1)
    
    frequencies = exp.(-(eltype(t).(0:(half_dim - 1))) .* scale)
    
    scaled_time = t isa Number ? t .* frequencies : t' .* frequencies
    sin_components = sin.(scaled_time)
    cos_components = cos.(scaled_time)
    
    if t isa Number
        return vcat(sin_components, cos_components)[1:T]
    end

    return vcat(sin_components, cos_components)[1:T,:]
end

function _precision(m::TabularDenoiser)
    return eltype(m._ps[].input_projection.weight)
end

function _tabular_time_embedding(chain, y, x, ps, st, use_scan)
    use_scan || return chain(vcat(y, x), ps, st)

    layers = Tuple(values(chain.layers))
    params = Tuple(values(ps))
    states = Tuple(values(st))

    yx = vcat(y, x)
    yx, _ = first(layers)(yx, first(params), first(states))

    middle_layers = layers[2:end-1]
    middle_params = params[2:end-1]
    middle_states = states[2:end-1]

    reference = first(middle_layers)
    reference_params = first(middle_params)
    num_weights = length(reference_params.weight)

    packed_params = hcat((
        vcat(vec(p.weight), p.bias) for p in middle_params
    )...)

    function scan_layer(x, packed)
        p = (
            weight = reshape(packed[1:num_weights], size(reference_params.weight)),
            bias = packed[num_weights+1:end],
        )
        return first(reference(x, p, first(middle_states)))
    end

    yx = _scan(scan_layer, yx, packed_params; input_axis=2)

    out, _ = last(layers)(yx, last(params), last(states))
    return out, st
end

function _to_named_tuple(m::TabularDenoiser)
    return (
        T                      = m.T,
        time_embedding_mlp     = m.time_embedding_mlp,
        input_projection       = m.input_projection,
        residual_layers        = m.residual_layers,
        time_projection_layers = m.time_projection_layers,
        output_projection      = m.output_projection,
        max_period             = _precision(m)(m.max_period)
    )
end

function _scan_denoiser_layers(m, y, x, context, ps, step_layer)
    layers, times = m.residual_layers, m.time_projection_layers
    fallback = () -> foldl(
        (state, i) -> step_layer(i, state)[1],
        eachindex(layers);
        init = x
    )
    _is_scan_tracing_input(x) || return fallback()

    compatible = !isempty(layers) &&
        hasproperty(ps.residual_layers[1], :bias) &&
        hasproperty(ps.time_projection_layers[1], :bias) &&
        all(layer -> typeof(layer) === typeof(layers[1]) && layer.activation === layers[1].activation, layers) &&
        all(layer -> typeof(layer) === typeof(times[1]) && layer.activation === times[1].activation, times)
    compatible || return fallback()

    feature_layer, time_layer = first(layers), first(times)
    feature_ps, time_ps = ps.residual_layers, ps.time_projection_layers

    num_feature_weights = length(feature_ps[1].weight)
    num_feature_biases = length(feature_ps[1].bias)
    num_time_weights = length(time_ps[1].weight)

    inputs = hcat((
        vcat(vec(feature_ps[i].weight), feature_ps[i].bias,
             vec(time_ps[i].weight), time_ps[i].bias)
        for i in eachindex(feature_ps)
    )...)

    function scan_layer(state, p)
        feature_weights = reshape(p[1:num_feature_weights], feature_layer.out_dims, feature_layer.in_dims)
        feature_bias = p[(num_feature_weights + 1):(num_feature_weights + num_feature_biases)]

        time_start = num_feature_weights + num_feature_biases + 1
        time_weights = reshape(p[time_start:(time_start + num_time_weights - 1)], time_layer.out_dims, time_layer.in_dims)
        time_bias = p[(time_start + num_time_weights):end]

        h = feature_layer.activation.(feature_weights * vcat(y, state) .+ feature_bias)
        t = time_layer.activation.(time_weights * context .+ time_bias)

        ndims(state) == 2 && ndims(t) == 1 && (t = reshape(t, :, 1))

        return h .+ t .+ state
    end

    yx = vcat(y, x)
    return _scan(scan_layer, yx, inputs; input_axis = 2)
end

function _sample_base_tabular_denoiser(m::NamedTuple, y, x, t, ps, st)
    static_time_features = compute_sinusoidal_frequencies(t, m.T, m.max_period)

    learned_time_context, new_time_st = _tabular_time_embedding(
        m.time_embedding_mlp,
        y,
        static_time_features,
        ps.time_embedding_mlp,
        st.time_embedding_mlp,
        _is_scan_tracing_input(x)
    )

    hidden_features, new_input_st = m.input_projection(
        vcat(y, x), ps.input_projection, st.input_projection
    )

    function step_layer(i, current_hidden)
        feature_layer = m.residual_layers[i]
        time_layer = m.time_projection_layers[i]

        transformed_features, new_feat_st = feature_layer(
            vcat(y, current_hidden),
            ps.residual_layers[i],
            st.residual_layers[i]
        )

        time_bias_shift, new_time_proj_st = time_layer(
            vcat(y, learned_time_context),
            ps.time_projection_layers[i],
            st.time_projection_layers[i]
        )

        if ndims(current_hidden) == 2 && ndims(time_bias_shift) == 1
            time_bias_shift = reshape(time_bias_shift, :, 1)
        end

        next_hidden = transformed_features .+ time_bias_shift .+ current_hidden
        return next_hidden, new_feat_st, new_time_proj_st
    end

    current_hidden = _scan_denoiser_layers(
        m, y, hidden_features, vcat(y, learned_time_context), ps, step_layer
    )

    out_features, new_out_st = m.output_projection(
        vcat(y, current_hidden), ps.output_projection, st.output_projection
    )

    updated_st = (
        time_embedding_mlp     = new_time_st,
        input_projection       = new_input_st,
        residual_layers        = st.residual_layers,
        time_projection_layers = st.time_projection_layers,
        output_projection      = new_out_st
    )

    return out_features, updated_st
end

function _sample(m::TabularDenoiser, y, x, t, ps, st)
    return _sample_base_tabular_denoiser(_to_named_tuple(m), y, x, t, ps, st)
end

function (m::TabularDenoiser)(y, x, t)
    return first(_sample(m, y, x, t, m._ps[], m._st[]))
end
