using Lux
using Random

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

@kwdef struct Transformer{M <: Lux.AbstractLuxLayer} <: AbstractContextEncoder
    input_dim::Int
    output_dim::Int
    d_model::Int = 32
    n_heads::Int = 4
    d_ff::Int = 64
    seq_len::Int = 8
    _model::M = build_transformer_model(input_dim, d_model, n_heads, d_ff, seq_len, output_dim)
    _ps::Ref{Any} = Ref{Any}(NamedTuple())
    _st::Ref{Any} = Ref{Any}(NamedTuple())

    function Transformer(
        input_dim::Int,
        output_dim::Int,
        d_model::Int,
        n_heads::Int,
        d_ff::Int,
        seq_len::Int,
        model::M,
        _ps::Ref{Any},
        _st::Ref{Any}
    ) where {M <: Lux.AbstractLuxLayer}
        
        if !compatible_transformer(d_model, n_heads, seq_len, output_dim)
            @error "Incompatible Transformer architecture!"
            throw(ArgumentError("Invalid Transformer dimensions"))
        end

        if isempty(_ps[]) || isempty(_st[])
            ps_val, st_val = Lux.setup(Random.default_rng(), model)
            _ps[] = ps_val
            _st[] = st_val
        end

        return new{M}(input_dim, output_dim, d_model, n_heads, d_ff, seq_len, model, _ps, _st)
    end
end

Transformer(input_dim::Int, output_dim::Int = input_dim; kwargs...) = Transformer(; input_dim = input_dim, output_dim = output_dim, kwargs...)

function _eval(cond_model::Transformer, x::Vector{<:AbstractFloat})::Vector
    if length(x) != cond_model.input_dim
        throw(DimensionMismatch("Expected input vector `x` of length $(cond_model.input_dim), got $(length(x))"))
    end

    model_input = repeat(reshape(x, :, 1, 1), 1, cond_model.seq_len, 1)

    st_test = Lux.testmode(cond_model._st[])
    out_matrix, _ = Lux.apply(cond_model.model, model_input, cond_model._ps[], st_test)

    return vec(out_matrix)
end
