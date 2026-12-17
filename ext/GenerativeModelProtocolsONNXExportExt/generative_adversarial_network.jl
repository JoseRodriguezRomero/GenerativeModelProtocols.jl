function _save_encode(file_name::String, protocol::GenerativeModelProtocols.GenerativeModelProtocol, ::GenerativeModelProtocols.GenerativeAdversarialNetwork)
    _base_save_encode(file_name, protocol)
end

function _save_decode(file_name::String, protocol::GenerativeModelProtocols.GenerativeModelProtocol, ::GenerativeModelProtocols.GenerativeAdversarialNetwork)
    _base_save_decode(file_name, protocol)
end

function _save_categorize(file_name::String, protocol::GenerativeModelProtocols.GenerativeModelProtocol, ::GenerativeModelProtocols.GenerativeAdversarialNetwork)
    _base_save_categorize(file_name, protocol)
end
