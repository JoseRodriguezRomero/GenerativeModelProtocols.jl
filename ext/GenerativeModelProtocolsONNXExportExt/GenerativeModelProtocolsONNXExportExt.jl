module GenerativeModelProtocolsONNXExportExt

import GenerativeModelProtocols
import ONNXExport
import MLUtils
import Lux

GenerativeModelProtocols._is_scan_tracing_input(::ONNXExport.ProbeArray) = true

function GenerativeModelProtocols._scan(
    f,
    state::ONNXExport.ProbeArray,
    scan_input::AbstractArray;
    input_axis::Int,
)
    states, _ = ONNXExport.scan_onnx(
        (state,),
        (ONNXExport.probe(scan_input),);
        scan_input_axes = (input_axis,),
        scan_output_axes = (1,),
        scan_output_directions = (false,),
    ) do state, input
        return f(state, input), fill(zero(eltype(state)))
    end
    return states[1]
end

function _velocity_field(model::GenerativeModelProtocols.NormalizingFlow, zt::AbstractMatrix)
    chain = model.velocity_field
    ps = model._ps[].velocity_field
    st = model._st[].velocity_field
    layers = Tuple(values(chain.layers))
    layer_ps = Tuple(values(ps))
    layer_st = Tuple(values(st))

    hidden = 2:(length(layers) - 1)

    x, _ = layers[1](zt, layer_ps[1], layer_st[1])
    scan_input = hcat((
        GenerativeModelProtocols._vae_flatten_parameters(layer_ps[i]) for i in hidden
    )...)
    x = GenerativeModelProtocols._scan(
        (x, p) -> first(
            layers[2](
                x,
                GenerativeModelProtocols._vae_unflatten_parameters(layer_ps[2], p),
                layer_st[2],
            ),
        ),
        x,
        scan_input;
        input_axis = 2,
    )
    
    return layers[end](x, layer_ps[end], layer_st[end])
end

function _export_normalizing_flow_velocity_field(file_name::String, model::GenerativeModelProtocols.NormalizingFlow)
    model_precision = GenerativeModelProtocols._precision(model)
    model_input_size = GenerativeModelProtocols._input_size(model)
    f(zt) = first(_velocity_field(model, zt))

    ONNXExport.save(file_name, f, ONNXExport.TypeInfo(model_precision, model_input_size + 1, :N))
end

function ONNXExport.save(file_name::String, protocol::GenerativeModelProtocols.GenerativeModelProtocol)
    if protocol.model isa GenerativeModelProtocols.NormalizingFlow
        @warn "Continous Normalizing Flows require an ODE solver. Exporting the model's velocity field."
        _export_normalizing_flow_velocity_field(file_name, protocol.model)
    else
        f(n) = GenerativeModelProtocols._eval(protocol, n[1])
        ONNXExport.save(file_name, f, ONNXExport.TypeInfo(Int64, 1, :N))
    end
end

end
