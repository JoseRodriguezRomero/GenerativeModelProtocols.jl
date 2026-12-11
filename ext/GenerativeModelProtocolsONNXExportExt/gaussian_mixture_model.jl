function _save_categorize(file_name::String, protocol::GenerativeModelProtocols.GenerativeModelProtocol, ::GenerativeModelProtocols.GaussianMixtureModel)
    f(x) = GenerativeModelProtocols._categorize(protocol.model, x)

    input_size = GenerativeModelProtocols.input_size(protocol)
    precision = GenerativeModelProtocols._precision(protocol.model)
    ONNXExport.save(file_name, f, ONNXExport.TypeInfo(precision, input_size, :A))
end

