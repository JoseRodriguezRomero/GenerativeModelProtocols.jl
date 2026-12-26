module GenerativeModelProtocols

using Lux
using Dates
using Printf
using Enzyme
using Random
using MLUtils
using StatsBase
using Optimisers
using LinearAlgebra
using DocStringExtensions

using Compat: @compat

export 
    # submodules
    ContextEncoders,
    GenerativeModels,
    # types
    AbstractContextEncoder,
    AbstractGenerativeModel,
    AbstractCategoricalGenerativeModel,
    GenerativeModelProtocol,
    # methods
    train!, 
    categorize, 
    encode, 
    decode, 
    input_size, 
    output_size,
    latent_size

abstract type AbstractContextEncoder end
abstract type AbstractGenerativeModel end
abstract type AbstractCategoricalGenerativeModel <: AbstractGenerativeModel end

macro default_main_group_name()
    return "generative_model_protocol"
end

macro default_metadata_group_name()
    return "metadata"
end

macro default_generative_model_group_name()
    return "generative_model"
end

@enum DataNormalization begin
    full_normalization   = 1
    no_normalization     = 2
    hybrid_normalization = 3
end

@compat public DataNormalization

"""
$TYPEDEF

A protocol containing a user-specified generative model, and all of its
parameters needed to train it and evaluate it. By default the training of the
generative model is done in the CPU, however, this can be changed by setting
`device` to a GPU device of preference.

# Structure Fields
$TYPEDFIELDS
"""
struct GenerativeModelProtocol{M<:AbstractGenerativeModel, C<:AbstractContextEncoder, F<:AbstractFloat}
    """Generative model architecture to be used."""
    model::M
    """Context encoder to use for input conditioning variables."""
    context_encoder::C
    """Vector containing all the data, scaled and shifted to have zero mean and unit variance, that is to be used for training."""
    training_data::Matrix{F}
    """Mean of the raw (unshifted and unscaled) training data."""
    mean_training_data::Tuple{Vararg{F}}
    """Variance of the raw (unshifted and unscaled) training data."""
    var_training_data::Tuple{Vararg{F}}
    """Determines if the training data should be normalized to have zero mean and unit variance when passed to the generative model."""
    normalize_data::Tuple{Vararg{Bool}}

    function GenerativeModelProtocol(
        model::M,
        context_encoder::C,
        training_data::Matrix{F},
        mean_training_data::Tuple{Vararg{F}},
        var_training_data::Tuple{Vararg{F}},
        normalize_data::Union{Bool,Tuple{Vararg{Bool}}},
    ) where {M<:AbstractGenerativeModel, C<:AbstractContextEncoder, F<:AbstractFloat}

        feature_count = isempty(training_data) ? length(mean_training_data) : (size(training_data, 1) - input_size(context_encoder))
        if normalize_data isa Bool
            normalize_mask = ntuple(_ -> normalize_data, feature_count)
        elseif isempty(training_data)
            normalize_mask = normalize_data
        else
            context_count = input_size(context_encoder)
            normalize_mask = ntuple(i -> normalize_data[context_count + i], feature_count)
        end

        return new{M,C,F}(model, context_encoder, training_data, mean_training_data, var_training_data, normalize_mask)
    end
end

function GenerativeModelProtocol(;
    model::M,
    context_encoder::C,
    training_data::Matrix{F}                        = zeros(Float32, input_size(model), 0),
    mean_training_data::Tuple{Vararg{F}}            = ntuple(_ -> zero(Float32), input_size(model)),
    var_training_data::Tuple{Vararg{F}}             = ntuple(_ -> one(Float32), input_size(model)),
    normalize_data::Union{Bool,Tuple{Vararg{Bool}}} = ntuple(_ -> true, input_size(model))
) where {M<:AbstractGenerativeModel, C<:AbstractContextEncoder, F<:AbstractFloat}
    return GenerativeModelProtocol(model, context_encoder, training_data, mean_training_data, var_training_data, normalize_data)
end

"""
    GenerativeModelProtocol(model::M, training_data::Matrix{<:AbstractFloat};
        normalize_data::Union{
            Bool,
            Tuple{Vararg{Bool}},
            GenerativeModelProtocols.DataNormalization
        } = GenerativeModelProtocols.hybrid_normalization,
        kwargs...) where {M<:AbstractGenerativeModel}

Convenience constructor to create a `GenerativeModelProtocol` with default
training parameters, optimiser and compute device.

# Arguments
 - `model<:AbstractGenerativeModel`: The generative model to use.
 - `training_data::Matrix{<:AbstractFloat}`: The training data to use.

# Keyword Arguments
 - `normalize_data`: Normalization mode used to the training data (default is `hybrid_normalization`)
 - `hybrid_normalization_threshold::AbstractFloat`: Threshold value used for hybrid mode training data normalization (default is `1.0E-6`).
 - `kwargs...`: Additional keyword arguments for the generative model protocol.
"""
function GenerativeModelProtocol(
    model::M, 
    training_data::Matrix{<:AbstractFloat}                            = zeros(Float32, input_size(model), 0);
    normalize_data::Union{Bool,Tuple{Vararg{Bool}},DataNormalization} = hybrid_normalization,
    hybrid_normalization_threshold::AbstractFloat                     = 1.0E-6,
    context_encoder::C                                                = ContextEncoders.Identity(size(training_data,1) - _conditioned_variables(model)),
    kwargs...
) where {M<:AbstractGenerativeModel,C<:AbstractContextEncoder}

    copy_training_data = deepcopy(training_data)

    if isempty(copy_training_data)
        copy_training_data = zeros(Float32, input_size(model), 0)
    end

    mean_training_data = vec(mean(copy_training_data, dims = 2))
    var_training_data = vec(var(copy_training_data, dims = 2))

    if normalize_data isa DataNormalization
        if normalize_data == no_normalization
            normalize_mask = ntuple(_ -> false, size(copy_training_data, 1))
        elseif normalize_data == full_normalization
            normalize_mask = ntuple(_ -> true, size(copy_training_data, 1))
        else
            normalize_mask = ntuple(i -> var_training_data[i] >= hybrid_normalization_threshold, size(copy_training_data, 1))
        end
    elseif normalize_data isa Bool
        normalize_mask = ntuple(_ -> normalize_data, size(copy_training_data, 1))
    else
        normalize_mask = normalize_data
        length(normalize_mask) == size(copy_training_data, 1) || throw(ArgumentError("normalize_data must have one value per data feature"))
    end

    context_count = input_size(context_encoder)
    for i in (context_count + 1):size(copy_training_data, 1)
        if normalize_mask[i]
            copy_training_data[i, :] .= (copy_training_data[i, :] .- mean_training_data[i]) ./ sqrt(var_training_data[i])
        end
    end

    return GenerativeModelProtocol(;
        training_data      = copy_training_data,
        mean_training_data = Tuple(mean_training_data),
        var_training_data  = Tuple(var_training_data),
        model              = model,
        normalize_data     = normalize_mask,
        context_encoder    = context_encoder,
        kwargs...
    )
end

function GenerativeModelProtocol(
    model::M, 
    context_encoder::C,
    training_data::Matrix{<:AbstractFloat} = zeros(Float32, input_size(model), 0);
    kwargs...
) where {M<:AbstractGenerativeModel,C<:AbstractContextEncoder}
    
    return GenerativeModelProtocol(
        model, 
        training_data;
        context_encoder = context_encoder,
        kwargs...
    )
end

"""
    GenerativeModelProtocols.default_optimiser(protocol::GenerativeModelProtocol)

Return the default optimiser for the generative model in the protocol.

# Arguments
 - `protocol::GenerativeModelProtocol`: The generative model protocol.
"""
function default_optimiser(protocol::GenerativeModelProtocol)
    return _default_optimiser(protocol.model)
end

@compat public default_optimiser

function _read_metadata end
function _read_model_metadata end

function _pairwise_metric_distance end
function earth_mover_distance end
function sinkhorn_distance end
function energy_distance end

@compat public earth_mover_distance
@compat public sinkhorn_distance
@compat public energy_distance

macro _read_metadata(saved_protocol, main_group_name, metadata_group_name)
    return :(_read_metadata($(esc(saved_protocol));
        $(main_group_name = esc(main_group_name)),
        $(metadata_group_name = esc(metadata_group_name))
    ))
end

macro _read_model_metadata(saved_protocol, main_group_name, generative_model_group_name)
    return :(_read_model_metadata($(esc(saved_protocol));
        $(main_group_name = esc(main_group_name)),
        $(generative_model_group_name = esc(generative_model_group_name))
    ))
end

"""
    GenerativeModelProtocol(saved_protocol::String;
        main_group_name::String = GenerativeModelProtocols.@default_main_group_name,
        metadata_group_name::String = GenerativeModelProtocols.@default_metadata_group_name,
        generative_model_group_name::String = GenerativeModelProtocols.@default_generative_model_group_name
    )

Load a generative model protocol from the specified saved protocol file.

**Attention**: To use this constructor first load `FileIO` and `HDF5` modules.

# Arguments
 - `saved_protocol::String`: The path to the saved protocol file.

# Keyword Arguments
 - `main_group_name::String`: The name of the main group in the saved protocol.
 - `generative_model_group_name::String`: The name of the generative model group in the saved protocol.
"""
function GenerativeModelProtocol(saved_protocol::String;
    main_group_name::String = GenerativeModelProtocols.@default_main_group_name,
    generative_model_group_name::String = GenerativeModelProtocols.@default_generative_model_group_name)

    model_metadata = @_read_model_metadata(saved_protocol, main_group_name, generative_model_group_name)

    function _gen_model(generative_model)
        if generative_model == variational_autoencoder
            return VariationalAutoencoder
        elseif generative_model == diffusion_model
            return DiffusionModel
        elseif generative_model == generative_adversarial_network
            return GenerativeAdversarialNetwork
        elseif generative_model == normalizing_flow
            return NormalizingFlow
        elseif generative_model == gaussian_mixture_model
            return GaussianMixtureModel
        end
    end

    model = _gen_model(model_metadata.generative_model)(
        saved_protocol;
        main_group_name             = main_group_name,
        generative_model_group_name = generative_model_group_name
    )

    input_size = length(model_metadata.mean_training_data)
    dummy_training_data = zeros(eltype(model_metadata.mean_training_data), input_size, 0)

    return GenerativeModelProtocol(;
        model              = model,
        training_data      = dummy_training_data,
        mean_training_data = model_metadata.mean_training_data,
        var_training_data  = model_metadata.var_training_data,
        normalize_data     = model_metadata.normalize_data
    )
end

"""
    GenerativeModelProtocol(saved_protocol::String, training_data::Matrix{<:AbstractFloat};
        main_group_name::String = GenerativeModelProtocols.@default_main_group_name,
        metadata_group_name::String = GenerativeModelProtocols.@default_metadata_group_name,
        generative_model_group_name::String = GenerativeModelProtocols.@default_generative_model_group_name
    )

Load a generative model protocol from the specified saved protocol file and
initialize it with the provided training data.

**Attention**: To use this constructor first load `FileIO` and `HDF5` modules.

# Arguments
 - `saved_protocol::String`: The path to the saved protocol file.
 - `training_data::Matrix{<:AbstractFloat}`: The training data to initialize the model with.

# Keyword Arguments
 - `main_group_name::String`: The name of the main group in the saved protocol.
 - `metadata_group_name::String`: The name of the metadata group in the saved protocol.
 - `generative_model_group_name::String`: The name of the generative model group in the saved protocol.
"""
function GenerativeModelProtocol(saved_protocol::String, training_data::Matrix{<:AbstractFloat};
    main_group_name::String = GenerativeModelProtocols.@default_main_group_name,
    generative_model_group_name::String = GenerativeModelProtocols.@default_generative_model_group_name)

    loaded_protocol = GenerativeModelProtocol(saved_protocol;
        main_group_name             = main_group_name,
        generative_model_group_name = generative_model_group_name
    )

    return GenerativeModelProtocol(;
        model              = loaded_protocol.model,
        training_data      = training_data,
        mean_training_data = convert.(eltype(training_data), loaded_protocol.mean_training_data),
        var_training_data  = convert.(eltype(training_data), loaded_protocol.var_training_data),
        normalize_data     = loaded_protocol.normalize_data
    )
end

function _train! end
function _input_size end
function _output_size end
function _latent_size end
function _eval end
function _sample end
function _encode end
function _decode end
function _categorize end
function _conditioned_variables end

macro _train!(protocol, model, print_log, epochs, print_epochs, batchsize, shuffle, shuffle_epochs, optimiser, device, precision, kwargs...)
    :(_train!($(esc(protocol)), $(esc(model));
        $(print_log = esc(print_log)),
        $(epochs = esc(epochs)),
        $(print_epochs = esc(print_epochs)),
        $(batchsize = esc(batchsize)),
        $(shuffle = esc(shuffle)),
        $(shuffle_epochs = esc(shuffle_epochs)),
        $(optimiser = esc(optimiser)),
        $(device = esc(device)),
        $(precision = esc(precision)),
        $(esc(kwargs...)))
    )
end

"""
    train!(protocol::GenerativeModelProtocol; kwargs...)

Method to train the model inside `protocol` with its `training_data`. This
method can be called again after it finishes to resume training.

# Arguments
 - `protocol`: The generative model protocol to train.

# Keyword Arguments (All Models)
 - `print_log::Bool`: Whether to print training logs (default is `true`).
 - `epochs::Int`: The number of epochs to train for (default is `100`).
 - `print_epochs::Int`: The number of epochs between each print of the training log (default is `5`).
 - `batchsize::Int`: The batch size for training (default is `32`).
 - `shuffle::Bool`: Whether to shuffle the training data (default is `true`).
 - `shuffle_epochs::Int`: The number of epochs between each shuffle of the training data (default is `100`).
 - `optimiser::Optimisers.AbstractRule`: The optimiser to use for training (default is `GenerativeModelProtocols.default_optimiser(protocol)`).
 - `device::Lux.MLDataDevices.AbstractDevice`: The device to use for training (default is `cpu_device()`).
 - `precision::Function`: The precision function for training (default is `f32`).

# Keyword Arguments (VariationalAutoencoder)
 - `β::AbstractFloat`: The β parameter for the VAE ELBO function (default is `1.0`).

# Keyword Arguments (GenerativeAdversarialNetwork)

**Attention**: Unlike all other generative models, `GenerativeAdversarialNetwork` needs a 2-element tuple of optimisers.

 - `β::AbstractFloat`: The β parameter for the VAE ELBO function (default is `1.0`).
 - `n_critic::Int`: The number of subiterations to train the critic in each training step (default is `5`).
 - `γ_vae::AbstractFloat`: The weight of the VAE ELBO in the VAE loss function (default is `1.0`).
 - `γ_wgan::AbstractFloat`: The weight of the Wasserstein distance in the VAE loss function (default is `1.0`).
 - `grad_penalty::Bool`: Whether to use gradient penalty in the WGAN loss function (default is `false`).
 - `λ::AbstractFloat`: The weight of the gradient penalty in the WGAN loss function (default is `10.0`).
 - `a::AbstractFloat`: The gradient norm target in the gradient penalty (default is `1.0`).
 - `weight_clipping::Bool`: Whether to use weight clipping in the WGAN loss function (default is `false`).
 - `clip_value::AbstractFloat`: The value to clip the weights and biases of the critic at each training step (default is `1.0`).
 - `optimiser::Tuple{<:Optimisers.AbstractRule, <:Optimisers.AbstractRule}`: The optimisers for the generator and critic for training.

"""
function train!(
    protocol::GenerativeModelProtocol;
    print_log::Bool                                            = true, 
    epochs::Int                                                = 100, 
    print_epochs::Int                                          = 5,
    batchsize::Int                                             = 32, 
    shuffle::Bool                                              = true, 
    shuffle_epochs::Int                                        = 100,
    optimiser::Union{AbstractRule,Tuple{Vararg{AbstractRule}}} = default_optimiser(protocol),
    device::MLDataDevices.AbstractDevice                       = cpu_device(),
    precision::Function                                        = f32, 
    kwargs...
)
    if isempty(protocol.training_data)
        keyword_arguments = (; print_log, epochs, print_epochs, batchsize,
            shuffle, shuffle_epochs, optimiser, device, precision, kwargs...)
        throw(MethodError(Core.kwcall, (keyword_arguments, train!, protocol)))
    end

    function _cast_obj(x)
        T = typeof(x)
        T((precision(getfield(x, i)) for i in 1:fieldcount(T))...)
    end

    if hasproperty(kwargs, :optimiser)
        kwargs = merge(kwargs, (; optimiser = _cast_obj(kwargs.optimiser)))
    end

    casted_kwargs = (; (key => precision(value) for (key, value) in pairs(kwargs))...)

    t₀ = time()
    trace = @_train!(
        protocol, 
        protocol.model,
        print_log, 
        epochs,
        print_epochs, 
        batchsize, 
        shuffle, 
        shuffle_epochs, 
        optimiser, 
        device, 
        precision, 
        casted_kwargs...
    )
    t₁ = time()

    Δt = t₁ - t₀
    elapsed = canonicalize(Second(round(Int, Δt)))
    println("Training took $elapsed.")

    return (trace = trace, elapsed = Δt)
end

function _precision(protocol::GenerativeModelProtocol)
    return _precision(protocol.model)
end

function _shift_and_scale(protocol::GenerativeModelProtocol, x::AbstractMatrix)
    T = _precision(protocol)
    result = T.(x)
    if !any(protocol.normalize_data)
        return result
    end

    feature_count = size(x, 1)
    feature_offset = length(protocol.mean_training_data) - feature_count
    normalization_offset = length(protocol.normalize_data) - feature_count
    shifts = T[
        protocol.normalize_data[normalization_offset + i] ?
        protocol.mean_training_data[feature_offset + i] : zero(T)
        for i in 1:feature_count
    ]
    scales = T[
        protocol.normalize_data[normalization_offset + i] ?
        sqrt(protocol.var_training_data[feature_offset + i]) : one(T)
        for i in 1:feature_count
    ]
    return (result .- reshape(shifts, :, 1)) ./ reshape(scales, :, 1)
end

function _shift_and_scale(protocol::GenerativeModelProtocol, x::AbstractVector)
    return _shift_and_scale(protocol, reshape(x, :, 1))[:]
end

function _unscale_and_unshift(protocol::GenerativeModelProtocol, x::AbstractMatrix)
    T = _precision(protocol)
    result = T.(x)
    if !any(protocol.normalize_data)
        return result
    end

    feature_count = size(x, 1)
    feature_offset = length(protocol.mean_training_data) - feature_count
    normalization_offset = length(protocol.normalize_data) - feature_count
    scales = T[
        protocol.normalize_data[normalization_offset + i] ?
        sqrt(protocol.var_training_data[feature_offset + i]) : one(T)
        for i in 1:feature_count
    ]
    shifts = T[
        protocol.normalize_data[normalization_offset + i] ?
        protocol.mean_training_data[feature_offset + i] : zero(T)
        for i in 1:feature_count
    ]
    return result .* reshape(scales, :, 1) .+ reshape(shifts, :, 1)
end

function _unscale_and_unshift(protocol::GenerativeModelProtocol, x::AbstractVector)
    return _unscale_and_unshift(protocol, reshape(x, :, 1))[:]
end

function _sample(protocol::GenerativeModelProtocol, y::AbstractMatrix, n_samples::Number; kwargs...)
    sample_count = n_samples isa Integer ? Int(n_samples) : n_samples

    if size(y,2) != n_samples
        throw(DimensionMismatch("The number of columns of y does not match n_samples."))
    end

    y_encoded = protocol.context_encoder(_precision(protocol).(y))
    return _unscale_and_unshift(protocol, _sample(protocol.model, y_encoded, sample_count; kwargs...))
end

function _sample(protocol::GenerativeModelProtocol, n_samples::Number; kwargs...)
    y = zeros(_precision(protocol), 0, n_samples)
    _sample(protocol, y, n_samples; kwargs...)
end

function (protocol::GenerativeModelProtocol)(y::Matrix, n_samples::Int; kwargs...)
    return _sample(protocol, y, n_samples; kwargs...)
end

function (protocol::GenerativeModelProtocol)(n_samples::Int; kwargs...)
    return _sample(protocol, n_samples; kwargs...)
end

function (protocol::GenerativeModelProtocol)(y::Vector; kwargs...)
    return _sample(protocol, reshape(y,:,1), 1; kwargs...)
end

function (protocol::GenerativeModelProtocol)(; kwargs...)
    return _sample(protocol, 1; kwargs...)
end

function _categorize(protocol::GenerativeModelProtocol, y::AbstractMatrix, x::AbstractMatrix)::AbstractMatrix
    y_encoded = protocol.context_encoder(_precision(protocol).(y))
    return _categorize(protocol.model, y_encoded, _shift_and_scale(protocol, x))
end

function _categorize(protocol::GenerativeModelProtocol, x::AbstractMatrix)::AbstractMatrix
    y = zeros(eltype(x), 0, size(x,2))
    return _categorize(protocol.model, y, _shift_and_scale(protocol, x))
end

"""
    categorize(protocol::GenerativeModelProtocol, y::Matrix, x::Matrix) -> Matrix

Batch compute the posterior probability distributions over the mixture
components for multiple input vectors. Each sample in the input AbstractMatrix `x` is
mapped to a normalized categorical probability vector where the k-th element
represents the conditional probability that the sample stems from the k-th
cluster.

# Arguments
 - `protocol::GenerativeModelProtocol`: The generative model protocol to use for categorization.
 - `y::Matrix`: The input conditioning variables. 
 - `x::Matrix`: The input for which to compute the posterior probability distributions.
"""
function categorize(protocol::GenerativeModelProtocol, y::Matrix, x::Matrix)::Matrix
    return _categorize(protocol, y, x)
end

"""
    categorize(protocol::GenerativeModelProtocol, x::Matrix) -> Matrix

Batch compute the posterior probability distributions over the mixture
components for multiple input vectors. Each sample in the input AbstractMatrix `x` is
mapped to a normalized categorical probability vector where the k-th element
represents the conditional probability that the sample stems from the k-th
cluster.

# Arguments
 - `protocol::GenerativeModelProtocol`: The generative model protocol to use for categorization.
 - `x::Matrix`: The input for which to compute the posterior probability distributions.
"""
function categorize(protocol::GenerativeModelProtocol, x::Matrix)::Matrix
    return _categorize(protocol, x)
end

"""
    categorize(protocol::GenerativeModelProtocol, y::Vector, x::Vector) -> Vector

Batch compute the posterior probability distributions over the mixture
components for multiple input vectors. Each sample in the input AbstractMatrix `x` is
mapped to a normalized categorical probability vector where the k-th element
represents the conditional probability that the sample stems from the k-th
cluster.

# Arguments
 - `protocol::GenerativeModelProtocol`: The generative model protocol to use for categorization.
 - `y::Vector`: The input conditioning variables. 
 - `x::Vector`: The input for which to compute the posterior probability distributions.
"""
function categorize(protocol::GenerativeModelProtocol, y::Vector, x::Vector)::Vector
    return _categorize(protocol, reshape(y,:,1), reshape(x,:,1))
end

"""
    categorize(protocol::GenerativeModelProtocol, x::Vector) -> Vector

Compute the posterior probability distribution over the mixture components for a
given input AbstractVector `x`. Returns a vector where the k-th element represents the
conditional probability that the input stems from the k-th categorical cluster
of the model.

# Arguments
 - `protocol::GenerativeModelProtocol`: The generative model protocol to use for categorization.
 - `x::Vector`: The input for which to compute the posterior probability distribution.
"""
function categorize(protocol::GenerativeModelProtocol, x::Vector)::Vector
    return _categorize(protocol, reshape(x,:,1))
end

function _encode(protocol::GenerativeModelProtocol, y::AbstractMatrix, x::AbstractMatrix; kwargs...)::AbstractMatrix
    y_encoded = protocol.context_encoder(_precision(protocol).(y))
    return _encode(protocol.model, y_encoded, _shift_and_scale(protocol, x); kwargs...)
end

function _encode(protocol::GenerativeModelProtocol, x::AbstractMatrix; kwargs...)::AbstractMatrix
    y = zeros(_precision(protocol), 0, size(x,2))
    return _encode(protocol, y, x; kwargs...)
end

"""
    encode(protocol::GenerativeModelProtocol, y::Matrix, x::Matrix; kwargs...) -> Matrix

Encodes the data space variable `x` into a latent space variable.

# Arguments
 - `protocol::GenerativeModelProtocol`: The generative model protocol to use for encoding.
 - `y::Matrix`: The input conditioning variables. 
 - `x::Matrix`: The input to encode.

# Keyword Arguments (NormalizingFlow)
 - `ode_solver`: The ODE solver to use for the normalizing flow.
 - `t_final::AbstractFloat`: The final time for the ODE solver.
"""
function encode(protocol::GenerativeModelProtocol, y::Matrix, x::Matrix; kwargs...)::Matrix
    return _encode(protocol, y, x; kwargs...)
end

"""
    encode(protocol::GenerativeModelProtocol, x::Matrix; kwargs...) -> Matrix

Encodes the data space variable `x` into a latent space variable.

# Arguments
 - `protocol::GenerativeModelProtocol`: The generative model protocol to use for encoding.
 - `x::Matrix`: The input AbstractMatrix to encode.

# Keyword Arguments (NormalizingFlow)
 - `ode_solver`: The ODE solver to use for the normalizing flow.
 - `t_final::AbstractFloat`: The final time for the ODE solver.
"""
function encode(protocol::GenerativeModelProtocol, x::Matrix; kwargs...)::Matrix
    return _encode(protocol, x; kwargs...)
end

"""
    encode(protocol::GenerativeModelProtocol, y::Vector, x::Vector; kwargs...) -> Vector

Encodes the data space variable `x` into a latent space variable.

# Arguments
 - `protocol::GenerativeModelProtocol`: The generative model protocol to use for encoding.
 - `y::Vector`: The input conditioning variables. 
 - `x::Vector`: The input vector to encode.

# Keyword Arguments (NormalizingFlow)
 - `ode_solver`: The ODE solver to use for the normalizing flow.
 - `t_final::AbstractFloat`: The final time for the ODE solver.
"""
function encode(protocol::GenerativeModelProtocol, y::Vector, x::Vector; kwargs...)::Vector
    return _encode(protocol, reshape(y,:,1), reshape(x,:,1); kwargs...)
end

"""
    encode(protocol::GenerativeModelProtocol, x::Vector; kwargs...) -> Vector

Encodes the data space variable `x` into a latent space variable.

# Arguments
 - `protocol::GenerativeModelProtocol`: The generative model protocol to use for encoding.
 - `x::Vector`: The input vector to encode.

# Keyword Arguments (NormalizingFlow)
 - `ode_solver`: The ODE solver to use for the normalizing flow.
 - `t_final::AbstractFloat`: The final time for the ODE solver.
"""
function encode(protocol::GenerativeModelProtocol, x::Vector; kwargs...)::Vector
    return _encode(protocol, reshape(x,:,1); kwargs...)
end

function _decode(protocol::GenerativeModelProtocol, y::AbstractMatrix, z::AbstractMatrix; kwargs...)::AbstractMatrix
    fp_y = protocol.context_encoder(_precision(protocol).(y))
    fp_z = _precision(protocol).(z)
    return _unscale_and_unshift(protocol, _decode(protocol.model, fp_y, fp_z; kwargs...))
end

function _decode(protocol::GenerativeModelProtocol, z::AbstractMatrix; kwargs...)::AbstractMatrix
    y = zeros(eltype(z), 0, size(z,2))
    return _decode(protocol, y, z; kwargs...)
end

"""
    decode(protocol::GenerativeModelProtocol, z::Matrix; kwargs...) -> Matrix

Decodes the latent space representations `z` back into the data space.

# Arguments
 - `protocol::GenerativeModelProtocol`: The generative model protocol to use for decoding.
 - `y::Matrix`: The input conditioning variables. 
 - `z::Matrix`: The latent space representations to decode.

# Keyword Arguments (NormalizingFlow)
 - `ode_solver`: The ODE solver to use for the normalizing flow.
 - `t_final::AbstractFloat`: The final time for the ODE solver.
"""
function decode(protocol::GenerativeModelProtocol, y::Matrix, z::Matrix; kwargs...)::Matrix
    return _decode(protocol, y, z; kwargs...)
end

"""
    decode(protocol::GenerativeModelProtocol, z::Matrix; kwargs...) -> Matrix

Decodes the latent space representations `z` back into the data space.

# Arguments
 - `protocol::GenerativeModelProtocol`: The generative model protocol to use for decoding.
 - `z::Matrix`: The latent space representations to decode.

# Keyword Arguments (NormalizingFlow)
 - `ode_solver`: The ODE solver to use for the normalizing flow.
 - `t_final::AbstractFloat`: The final time for the ODE solver.
"""
function decode(protocol::GenerativeModelProtocol, z::Matrix; kwargs...)::Matrix
    return _decode(protocol, z; kwargs...)
end

"""
    decode(protocol::GenerativeModelProtocol, z::Vector; kwargs...) -> Vector

Decodes the latent space representations `z` back into the data space.

# Arguments
 - `protocol::GenerativeModelProtocol`: The generative model protocol to use for decoding.
 - `y::Vector`: The input conditioning variables.
 - `z::Vector`: The latent space representations to decode.

# Keyword Arguments (NormalizingFlow)
 - `ode_solver`: The ODE solver to use for the normalizing flow.
 - `t_final::AbstractFloat`: The final time for the ODE solver.
"""
function decode(protocol::GenerativeModelProtocol, y::Vector, z::Vector; kwargs...)::Vector
    return _decode(protocol, reshape(y,:,1), reshape(z,:,1); kwargs...)
end

"""
    decode(protocol::GenerativeModelProtocol, z::Vector; kwargs...) -> Vector

Decodes the latent space representations `z` back into the data space.

# Arguments
 - `protocol::GenerativeModelProtocol`: The generative model protocol to use for decoding.
 - `z::Vector`: The latent space representations to decode.

# Keyword Arguments (NormalizingFlow)
 - `ode_solver`: The ODE solver to use for the normalizing flow.
 - `t_final::AbstractFloat`: The final time for the ODE solver.
"""
function decode(protocol::GenerativeModelProtocol, z::Vector; kwargs...)::Vector
    return _decode(protocol, reshape(z,:,1); kwargs...)
end

"""
    input_size(protocol::GenerativeModelProtocol) -> Int

Returns the dimension size of an input vector.

# Arguments
 - `protocol::GenerativeModelProtocol`: The generative model protocol to use.
"""
function input_size(protocol::GenerativeModelProtocol)::Int
    return _input_size(protocol.model)
end

"""
    output_size(protocol::GenerativeModelProtocol) -> Int

Returns the dimension size of an output vector.

# Arguments
 - `protocol::GenerativeModelProtocol`: The generative model protocol to use.
"""
function output_size(protocol::GenerativeModelProtocol)::Int
    return _output_size(protocol.model)
end

"""
    latent_size(protocol::GenerativeModelProtocol) -> Int

Returns the dimension size of an encoded latent vector.

# Arguments
 - `protocol::GenerativeModelProtocol`: The generative model protocol to use.
"""
function latent_size(protocol::GenerativeModelProtocol)::Int
    return _latent_size(protocol.model)
end

"""
    conditioning_dim(protocol::GenerativeModelProtocol) -> Int

Returns the number of conditioning input variables of the model.

# Arguments
 - `protocol::GenerativeModelProtocol`: The generative model protocol to use.
"""
function conditioning_dim(protocol::GenerativeModelProtocol)::Int
    return _conditioning_dim(protocol.model)
end

"""
    conditioned_variables(protocol::GenerativeModelProtocol) -> Int

Returns the number of conditioned modeled variables of the model.

# Arguments
 - `protocol::GenerativeModelProtocol`: The generative model protocol to use.
"""
function conditioned_variables(protocol::GenerativeModelProtocol)::Int
    return _conditioned_variables(protocol.model)
end

function _save_metadata end

macro _save_metadata(file, main_group_name, metadata_group_name, metadata)
    return :(_save_metadata($(esc(file));
        main_group_name     = $(esc(main_group_name)),
        metadata_group_name = $(esc(metadata_group_name)),
        metadata            = $(esc(metadata))
    ))
end

function _save_model end

macro _save_model(file, model, main_group_name, generative_model_group_name)
    return :(_save_model($(esc(file)), $(esc(model));
        $(main_group_name = esc(main_group_name)),
        $(generative_model_group_name = esc(generative_model_group_name))
    ))
end

function _save_model_metadata end

macro _save_model_metadata(file, protocol, main_group_name, generative_model_group_name)
    return :(_save_model_metadata($(esc(file)), $(esc(protocol));
        $(main_group_name = esc(main_group_name)),
        $(generative_model_group_name = esc(generative_model_group_name))
    ))
end

function _save(file::String, protocol::GenerativeModelProtocol;
    main_group_name::String = @default_main_group_name,
    metadata_group_name::String = @default_metadata_group_name,
    generative_model_group_name::String = @default_generative_model_group_name,
    metadata::Union{Dict{String,Any}, NamedTuple, Nothing} = nothing)
    @_save_model(file, protocol.model, main_group_name, generative_model_group_name)
    @_save_model_metadata(file, protocol, main_group_name, generative_model_group_name)
    @_save_metadata(file, main_group_name, metadata_group_name, metadata)
end

function save end
function load end

@compat public save
@compat public load

function Base.display(protocol::GenerativeModelProtocol)
    println("$(Base.typename(typeof(protocol)).wrapper):")
    println("training_data      = $(summary(protocol.training_data))")
    println("mean_training_data = $(summary(protocol.mean_training_data))")
    println("var_training_data  = $(summary(protocol.var_training_data))")
    println("model              = $(Base.typename(typeof(protocol.model)).wrapper)")
    println("context_encoder    = $(Base.typename(typeof(protocol.context_encoder)).wrapper)")
end

include("auxiliary/auxiliary.jl")
include("context_encoders/context_encoders.jl")
include("generative_models/generative_models.jl")

end
