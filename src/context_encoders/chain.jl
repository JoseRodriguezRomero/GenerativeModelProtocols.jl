struct ContextChain{M <: Lux.AbstractLuxLayer, P <: NamedTuple, S <: NamedTuple} <: AbstractContextEncoder
    chain::M
    _ps::Base.RefValue{P}
    _st::Base.RefValue{S}

    function ContextChain(
        chain::M,
        _ps::Base.RefValue{P},
        _st::Base.RefValue{S},
    ) where {M <: Lux.AbstractLuxLayer, P <: NamedTuple, S <: NamedTuple}

        if isempty(_ps[]) || isempty(_st[])
            ps_val, st_val = Lux.setup(Random.default_rng(), chain)

            ps_nt = (; context_encoder = ps_val)
            st_nt = (; context_encoder = st_val)

            _ps = Ref(ps_nt)
            _st = Ref(st_nt)
        end

        return new{M, typeof(_ps[]), typeof(_st[])}(chain, _ps, _st)
    end
end

@compat public ContextChain

function ContextChain(
    chain::Lux.AbstractLuxLayer; 
    _ps = Ref(NamedTuple()), 
    _st = Ref(NamedTuple()))

    return ContextChain(chain, _ps, _st)
end

function ContextChain(
    input_size::Int,
    output_size::Int;
    hidden_layers::Int            = 5,
    hidden_layer_size::Int        = 32,
    activation_function::Function = swish
)
    chain = Lux.Chain((
        Dense(input_size => hidden_layer_size, activation_function),
        ntuple(
            _ -> Dense(hidden_layer_size => hidden_layer_size, activation_function),
            hidden_layers - 1,
        )...,
        Dense(hidden_layer_size => output_size),
    ))

    return ContextChain(chain)
end

function _apply_context_encoder_chain(
    layer::Enzyme.Const,
    x,
    ps,
    st,
)
    Lux.apply(layer.val, x, ps, st)
end

_input_size(context_encoder::ContextChain) = first(values(context_encoder.chain.layers)).in_dims
_output_size(context_encoder::ContextChain) = last(values(context_encoder.chain.layers)).out_dims

function _eval(
    context_encoder::ContextChain,
    y::AbstractMatrix,
    ps::NamedTuple,
    st::NamedTuple,
)::AbstractMatrix
    out, _ = _apply_context_encoder_chain(
        Enzyme.Const(context_encoder.chain),
        y,
        ps.context_encoder,
        Lux.testmode(st.context_encoder),
    )

    return out
end

function _eval(context_encoder::ContextChain, y::AbstractMatrix)::AbstractMatrix
    return _eval(context_encoder, y, context_encoder._ps[], context_encoder._st[])
end
