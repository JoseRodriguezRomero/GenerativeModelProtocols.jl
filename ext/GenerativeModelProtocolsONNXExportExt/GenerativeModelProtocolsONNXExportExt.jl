module GenerativeModelProtocolsONNXExportExt

import GenerativeModelProtocols
import ONNXExport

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

end
