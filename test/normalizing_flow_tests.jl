include("utility_utils/tests_base_utils.jl")

@testset "NormalizingFlow Tests" begin
    @testset "Constructors Tests" begin
        input_size = 3

        model = GenerativeModelProtocols.NormalizingFlow(input_size)
        @test isa(model, GenerativeModelProtocols.NormalizingFlow)
    end

    @testset "Data Normalization" begin
        model = GenerativeModelProtocols.NormalizingFlow(3)
        test_data_normalization(model)
    end

    @testset "Train Test" begin
        train_data = make_test_train_data(50)

        input_size = size(train_data,1)

        model = GenerativeModelProtocols.NormalizingFlow(input_size)
        test_train_model(model, train_data)
        test_train_model_no_data(model, input_size)
        test_train_model_reactant(model, train_data)
    end

    @testset "Incompatible NormalizingFlow Architecture Test" begin
        input_size = 3
        hidden_layer_size = 16
        activation_function = relu

        velocity_field = Chain(
            Dense(input_size => hidden_layer_size, activation_function),
            Dense(hidden_layer_size => hidden_layer_size, activation_function),
            Dense(hidden_layer_size => input_size)
        )

        @test_throws Exception GenerativeModelProtocols.NormalizingFlow(; velocity_field = velocity_field)
    end

    @testset "Make Synthetic Data Test" begin
        input_size = 2

        model = GenerativeModelProtocols.NormalizingFlow(input_size)
        test_model_make_synthetic_data(model, input_size)
    end

    @testset "Distribution Distance Test" begin
        train_data = make_test_train_data(10)

        input_size = size(train_data,1)

        model = GenerativeModelProtocols.NormalizingFlow(input_size)
        protocol = GenerativeModelProtocol(model, train_data)

        @test GenerativeModelProtocols.energy_distance(protocol) != 0.0
        @test GenerativeModelProtocols.earth_mover_distance(protocol) != 0.0
        @test GenerativeModelProtocols.sinkhorn_distance(protocol) != 0.0
    end

    @testset "Encode/Decode Test" begin
        input_size = 3

        model = GenerativeModelProtocols.NormalizingFlow(input_size)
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
        @test size(z) == (input_size, size(x,2))
    end

    @testset "Display Test" begin
        input_size = 3

        model = GenerativeModelProtocols.NormalizingFlow(input_size)
        test_model_display_no_data(model, input_size)
        test_model_display(model, input_size)
    end

    @testset "Save and Load Test" begin
        input_size = 3

        dummy_test_data = randn(Float32, input_size, 100)

        model = GenerativeModelProtocols.NormalizingFlow(input_size)
        randomize_normalizing_flow!(model)

        save_path = joinpath(@__DIR__(), "test_nf_model.h5")
        test_model_save(save_path, model, input_size)
        
        loaded_protocol = GenerativeModelProtocol(save_path, dummy_test_data)
        loaded_model = loaded_protocol.model
        test_compare_models(model, loaded_model)

        remove_file(save_path)
    end

    @testset "ONNX Exporting Test" begin
        input_size = 3
        model = GenerativeModelProtocols.NormalizingFlow(input_size)

        function batch_test(ode_solver)
            test_model_onnx_export("nf.onnx", model; 
                ode_solver = ode_solver(; t0 = 0.0f0, t1 = 1.0f0, t_steps = 25))
            test_model_onnx_export("nf_encode.onnx", model, :encode, true;
                ode_solver = ode_solver(; t0 = 0.0f0, t1 = 1.0f0, t_steps = 25))
            test_model_onnx_export("nf_decode.onnx", model, :decode, true;
                ode_solver = ode_solver(; t0 = 1.0f0, t1 = 0.0f0, t_steps = 25))
            test_model_onnx_export("nf_categorize.onnx", model, :categorize, false;
                ode_solver = ode_solver(; t0 = 0.0f0, t1 = 1.0f0, t_steps = 25))
        end

        batch_test(GenerativeModelProtocols.ONNXRK4)
        batch_test(GenerativeModelProtocols.ONNXTsit5) 
    end
end
