struct Identity <: AbstractContextEncoder
    input_size::Int

    _ps::Ref{NamedTuple}
    _st::Ref{NamedTuple}
end

Identity(input_size::Int) = Identity(
    input_size,
    Ref{NamedTuple}((; context_encoder = (;))),
    Ref{NamedTuple}((; context_encoder = (;)))
)

@compat public Identity

_input_size(context_model::Identity) = context_model.input_size
_output_size(context_model::Identity) = context_model.input_size

function _eval(context_model::Identity, y::AbstractMatrix)::AbstractMatrix
    input_dim = _input_size(context_model)

    if size(y, 1) != input_dim
        throw(DimensionMismatch("Expected input matrix with $(input_dim) rows, got $(size(y, 1))"))
    end

    return y
end
