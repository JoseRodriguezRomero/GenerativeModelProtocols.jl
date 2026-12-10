include("utility_utils/tests_base_utils.jl")

@testset "VariationalAutoencoder Tests" begin
    @testset "Constructors Tests" begin
        input_size = 3
        latent_dim = 3

        model_1 = GenerativeModelProtocols.VariationalAutoencoder(input_size, latent_dim)
        randomize_variational_autoencoder!(model_1)

        model_2 = GenerativeModelProtocols.VariationalAutoencoder(model_1.encoders, model_1.decoders)
        model_3 = GenerativeModelProtocols.VariationalAutoencoder(;
            encoders = model_1.encoders,
            decoders = model_1.decoders
        )

        model_2._ps[] = merge(model_2._ps[], model_1._ps[])
        model_3._ps[] = merge(model_3._ps[], model_1._ps[])

        @test isa(model_1, GenerativeModelProtocols.VariationalAutoencoder)
        @test isa(model_2, GenerativeModelProtocols.VariationalAutoencoder)
        @test isa(model_3, GenerativeModelProtocols.VariationalAutoencoder)

        test_compare_models(model_1, model_2)
        test_compare_models(model_1, model_3)
        test_compare_models(model_2, model_3)
    end

    @testset "Data Normalization" begin
        model = GenerativeModelProtocols.VariationalAutoencoder(3, 2)
        test_data_normalization(model)
    end

    @testset "Train Test" begin
        train_data = make_test_train_data(50)

        input_size = size(train_data, 1)
        latent_dim = 2
        latent_layers = 2

        model = GenerativeModelProtocols.VariationalAutoencoder(input_size, latent_dim, latent_layers)
        test_train_model(model, train_data; β = 0.1)
        test_train_model_no_data(model, input_size; β = 0.1)
        test_train_model_reactant(model, train_data; β = 0.1)
    end

    @testset "Incompatible VariationalAutoencoder Architecture Test" begin
        VAE = GenerativeModelProtocols.VariationalAutoencoder

        @test !GenerativeModelProtocols.compatible_vae_model(NamedTuple(), NamedTuple())

        # Test incompatible input dimensions
        encoders = example_encoder(2, 2, 3)
        decoders = example_decoder(1, 2, 3)
        @test_throws Exception VAE(encoders, decoders)

        # Test incompatible latent dimensions
        encoders = example_encoder(2, 2, 3)
        decoders = example_decoder(2, 1, 3)
        @test_throws Exception VAE(encoders, decoders)

        # Test incompatible latent layers
        encoders = example_encoder(2, 2, 3)
        decoders = example_decoder(2, 2, 2)
        @test_throws Exception VAE(encoders, decoders)

        # Test incompatible activation function encoder
        encoders = example_encoder(2, 2, 3; activation_function = sin)
        decoders = example_decoder(2, 2, 3)
        @test_throws Exception VAE(encoders, decoders)

        # Test incompatible activation function decoder
        encoders = example_encoder(2, 2, 3)
        decoders = example_decoder(2, 2, 3; activation_function = sin)
        @test_throws Exception VAE(encoders, decoders)
    end

    @testset "Make Synthetic Data Test" begin
        input_size = 3
        latent_dim = 3
        model = GenerativeModelProtocols.VariationalAutoencoder(input_size, latent_dim)
        test_model_make_synthetic_data(model, input_size)
    end

    @testset "Distribution Distance Test" begin
        train_data = make_test_train_data(10)

        input_size = size(train_data, 1)
        latent_dim = 2
        latent_layers = 2

        model = GenerativeModelProtocols.VariationalAutoencoder(input_size, latent_dim, latent_layers)
        protocol = GenerativeModelProtocol(model, train_data)

        @test GenerativeModelProtocols.energy_distance(protocol) != 0.0
        @test GenerativeModelProtocols.earth_mover_distance(protocol) != 0.0
        @test GenerativeModelProtocols.sinkhorn_distance(protocol) != 0.0
    end

    @testset "Encode/Decode Test" begin
        input_size = 3
        latent_dim = 2
        latent_layers = 2
        model = GenerativeModelProtocols.VariationalAutoencoder(input_size, latent_dim, latent_layers)
        protocol = make_empty_data_prot(model, input_size)

        # Vector single call
        x = protocol()
        z = encode(protocol, x)
        x̂ = decode(protocol, z)

        @test isa(x, Vector)
        @test isa(z, Vector)

        @test isa(x̂, Vector)
        @test length(x) == length(x̂)

        # Matrix batch call
        x = protocol(100)
        z = encode(protocol, x)
        x̂ = decode(protocol, z)

        @test isa(x, Matrix)
        @test isa(z, Matrix)

        @test isa(x̂, Matrix)
        @test size(x) == size(x̂)
        @test size(z) == (latent_dim, size(x,2))
    end

    @testset "Display Test" begin
        input_size = 3
        latent_dim = 2
        
        model = GenerativeModelProtocols.VariationalAutoencoder(input_size, latent_dim)
        test_model_display(model, input_size)
        test_model_display_no_data(model, input_size)
    end

    @testset "Save and Load Test" begin
        input_size = 3
        latent_dim = 2
        latent_layers = 2

        dummy_test_data = randn(Float32, input_size, 100)

        model = GenerativeModelProtocols.VariationalAutoencoder(input_size, latent_dim, latent_layers)
        randomize_variational_autoencoder!(model)

        save_path = joinpath(@__DIR__(), "test_vae_model.h5")
        test_model_save(save_path, model, input_size)
        
        loaded_protocol = GenerativeModelProtocol(save_path, dummy_test_data)
        loaded_model = loaded_protocol.model
        test_compare_models(model, loaded_model)

        remove_file(save_path)
    end

    @testset "ONNX Exporting Test" begin
        input_size = 3
        latent_dim = 2
        latent_layers = 2

        model = GenerativeModelProtocols.VariationalAutoencoder(input_size, latent_dim, latent_layers)
        test_model_onnx_export("nf.onnx", model)
        test_model_onnx_export("nf_encode.onnx", model, :encode, true)
        test_model_onnx_export("nf_decode.onnx", model, :decode, true)
        test_model_onnx_export("nf_categorize.onnx", model, :categorize, false)
    end
end
