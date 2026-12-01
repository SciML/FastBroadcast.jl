using PerformanceTestTools
using SafeTestsets
using SciMLTesting
using Test

run_tests(;
    core = function ()
        @safetestset "FastBroadcast" begin
            include(joinpath(@__DIR__, "core_tests.jl"))
        end
        for (backend, other) in ((:ThreadTeams, :Polyester), (:Polyester, :ThreadTeams))
            backend_ext = Symbol("FastBroadcast", backend, "Ext")
            other_ext = Symbol("FastBroadcast", other, "Ext")
            script = """
            using FastBroadcast, Test, $backend
            @testset verbose = true "Threaded assignments ($backend)" begin
                @test Base.get_extension(FastBroadcast, $(repr(backend_ext))) !== nothing
                @test Base.get_extension(FastBroadcast, $(repr(other_ext))) === nothing
                include($(repr(joinpath(@__DIR__, "threaded_assignment_tests.jl"))))
            end
            using $other
            @testset "ThreadTeams precedence ($backend loaded first)" begin
                @test Base.get_extension(FastBroadcast, $(repr(other_ext))) !== nothing
                teams = Base.get_extension(FastBroadcast, :FastBroadcastThreadTeamsExt)
                dst = zeros(Int, 4)
                bc = Base.Broadcast.broadcasted(+, [1, 2, 3, 4], 1)
                @test which(FastBroadcast.fast_materialize_threaded, (typeof(bc),)).module === teams
                @test which(FastBroadcast.fast_materialize_threaded!, (typeof(dst), typeof(bc))).module === teams
            end
            """
            cmd = `$(Base.julia_cmd()) --startup-file=no --threads=$(Threads.nthreads()) --check-bounds=yes --project=$(Base.active_project()) -e $script`
            @test success(pipeline(cmd; stdout = stdout, stderr = stderr))
        end
        @safetestset "DimensionMismatch" begin
            include(joinpath(@__DIR__, "dimensionmismatch_tests.jl"))
        end
        # vectorization_tests.jl must run in a child process started with
        # `--check-bounds=no` (PerformanceTestTools spawns one) so its
        # `@allocated == 0` assertions actually run; under Pkg.test's default
        # `--check-bounds=yes` the `check_bounds != 1` guard would skip them.
        return VERSION >= v"1.6" &&
            PerformanceTestTools.@include("vectorization_tests.jl")
    end,
    qa = (; env = joinpath(@__DIR__, "qa"), body = joinpath(@__DIR__, "qa", "qa.jl")),
    # Match the pre-conversion dispatcher: GROUP=All (the unset default) ran only
    # Core; QA was its own lane and never part of All.
    all = ["Core"],
)
