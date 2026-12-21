include("chain.jl")
include("identity.jl")
include("transformer.jl")

function (context_encoder::AbstractContextEncoder)(y::AbstractMatrix)
    return _eval(context_encoder, y)
end
