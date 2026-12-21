function compatible_transformer(d_model::Int, n_heads::Int, seq_len::Int, output_dim::Int)
    return d_model > 0 && n_heads > 0 && seq_len > 0 && output_dim > 0 && (d_model % n_heads == 0)
end

function build_transformer_model(
    input_dim::Int,
    d_model::Int,
    n_heads::Int,
    d_ff::Int,
    seq_len::Int,
    output_dim::Int
)
    return Chain(
        Dense(input_dim => d_model),
        SkipConnection(
            Chain(
                x -> (x, x, x),
                MultiHeadAttention(d_model; nheads = n_heads),
                first
            ),
            +
        ),
        LayerNorm((d_model, 1)),
        SkipConnection(
            Chain(
                Dense(d_model => d_ff, gelu),
                Dense(d_ff => d_model)
            ),
            +
        ),
        LayerNorm((d_model, 1)),
        FlattenLayer(),
        Dense(d_model * seq_len => output_dim)
    )
end

struct Transformer{M <: Lux.AbstractLuxLayer, P <: NamedTuple, S <: NamedTuple} <: AbstractContextEncoder
    seq_len::Int
    model::M
    _ps::Base.RefValue{P}
    _st::Base.RefValue{S}

    function Transformer(
        seq_len::Int,
        model::M,
        _ps::Base.RefValue{P} = Ref(NamedTuple()),
        _st::Base.RefValue{S} = Ref(NamedTuple())
    ) where {M <: Lux.AbstractLuxLayer, P <: NamedTuple, S <: NamedTuple}
        if isempty(_ps[]) || isempty(_st[])
            ps_val, st_val = Lux.setup(Random.default_rng(), model)
            _ps[] = (; context_encoder = ps_val)
            _st[] = (; context_encoder = st_val)
        end

        return new{M, typeof(_ps[]), typeof(_st[])}(seq_len, model, _ps, _st)
    end
end

function Transformer(; 
    seq_len::Int, 
    model::Lux.AbstractLuxLayer, 
    _ps = Ref(NamedTuple()), 
    _st = Ref(NamedTuple())
)
    return Transformer(seq_len, model, _ps, _st)
end


@compat public Transformer

function Transformer(input_dim::Int, output_dim::Int; 
    d_model::Int = 32, 
    n_heads::Int = 4, 
    d_ff::Int = 64, 
    seq_len::Int = 8
)
    if !compatible_transformer(d_model, n_heads, seq_len, output_dim)
        @error "Incompatible Transformer architecture!"
        throw(ArgumentError("Invalid Transformer dimensions"))
    end

    model = Chain(
        Dense(input_dim => d_model),
        SkipConnection(
            Chain(
                x -> (x, x, x),
                MultiHeadAttention(d_model; nheads = n_heads),
                first
            ),
            +
        ),
        LayerNorm((d_model, 1)),
        SkipConnection(
            Chain(
                Dense(d_model => d_ff, gelu),
                Dense(d_ff => d_model)
            ),
            +
        ),
        LayerNorm((d_model, 1)),
        FlattenLayer(),
        Dense(d_model * seq_len => output_dim)
    )

    return Transformer(; seq_len = seq_len, model = model)
end

_input_size(context_model::Transformer) = context_model.model.layers[1].in_dims
_output_size(context_model::Transformer) = context_model.model.layers[end].out_dims

function _apply_context_encoder_transformer(
    layer::Enzyme.Const,
    x,
    ps,
    st,
)
    Lux.apply(layer.val, x, ps, st)
end

function _eval(
    context_encoder::Transformer,
    y::AbstractMatrix,
    ps::NamedTuple,
    st::NamedTuple,
)::AbstractMatrix

    input_dim = _input_size(context_encoder)

    size(y, 1) == input_dim ||
        throw(DimensionMismatch(
            "Expected input matrix with $(input_dim) rows, got $(size(y, 1))"
        ))

    batch_size = size(y, 2)
    model_input = repeat(
        reshape(y, input_dim, 1, batch_size),
        1,
        context_encoder.seq_len,
        1,
    )

    out_matrix, _ = _apply_context_encoder_transformer(
        Enzyme.Const(context_encoder.model),
        model_input,
        ps.context_encoder,
        Lux.testmode(st.context_encoder),
    )

    return out_matrix
end

function _eval(context_encoder::Transformer, y::AbstractMatrix)::AbstractMatrix
    return _eval(context_encoder, y, context_encoder._ps[], context_encoder._st[])
end
