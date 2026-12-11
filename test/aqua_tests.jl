using Aqua

using GenerativeModelProtocols

@testset "Aqua.jl" begin
  Aqua.test_all(
  GenerativeModelProtocols;
  ambiguities=(exclude=[], broken=false),
  stale_deps=(ignore=[:ONNXExport],),
  deps_compat=(ignore=Symbol[],),
  piracies=true,
  persistent_tasks=true
  )
end

