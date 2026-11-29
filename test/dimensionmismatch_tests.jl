using FastBroadcast
using ThreadTeams
using Test

A = rand(4, 2)
v = rand(8)
@test_throws Base.DimensionMismatch @.. A = v

include("threaded_assignment_tests.jl")

@testset "Polyester compatibility" begin
    script = """
    push!(LOAD_PATH, $(repr(dirname(Base.active_project()))))
    using FastBroadcast, Polyester, Test
    @test Base.get_extension(FastBroadcast, :FastBroadcastPolyesterExt) !== nothing
    @test Base.get_extension(FastBroadcast, :FastBroadcastThreadTeamsExt) === nothing
    include($(repr(joinpath(@__DIR__, "threaded_assignment_tests.jl"))))
    """
    cmd = `$(Base.julia_cmd()) --startup-file=no --threads=$(Threads.nthreads()) --project=$(Base.active_project()) -e $script`
    @test success(pipeline(cmd; stdout = stdout, stderr = stderr))
end
