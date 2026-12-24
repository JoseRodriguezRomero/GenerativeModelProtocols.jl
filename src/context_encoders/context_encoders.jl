module ContextEncoders

using GenerativeModelProtocols
using Compat: @compat

import Enzyme
import Lux

include("chain.jl")
include("identity.jl")
include("transformer.jl")

function (context_encoder::AbstractContextEncoder)(y::AbstractMatrix)
    return _eval(context_encoder, y)
end

function _loss(::AbstractContextEncoder, y::AbstractMatrix)
    return zero(eltype(y))
end

end
