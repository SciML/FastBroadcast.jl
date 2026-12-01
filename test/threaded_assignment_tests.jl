@testset "Threaded assignment axes" begin
    src = [1, 2, 3, 4]
    @test (@.. thread = true src + 1) == src .+ 1
    vector_dest = similar(src)
    @test (@.. thread = true vector_dest = src + 1) == src .+ 1

    matrix_src = reshape(1:35, 5, 7)
    dest = fill(-1, 5)
    @test_throws DimensionMismatch @.. dest = matrix_src + 1
    @test dest == fill(-1, 5)

    fill!(dest, -1)
    @test_throws DimensionMismatch @.. thread = true dest = matrix_src + 1
    @test dest == fill(-1, 5)

    singleton_src = reshape(1:5, 5, 1)
    @test (@.. thread = true dest = singleton_src + 1) == vec(singleton_src) .+ 1
end

@testset "Empty threaded blocks" begin
    for dims in ((0, 7), (2, 0, 7), (7, 0))
        src = zeros(Int, dims)
        dest = similar(src)
        @test (@.. thread = true dest = src + 1) === dest
        @test dest == src .+ 1
    end
    for (dst_shape, src_shape) in (((0, 7), (0, 8)), ((7, 0), (8, 0)))
        dest = zeros(Int, dst_shape)
        src = zeros(Int, src_shape)
        @test_throws DimensionMismatch @.. thread = true dest = src + 1
    end
end

@testset "Threaded tuple assignment" begin
    src = (1, 2, 3, 4)
    dest = zeros(Int, length(src))
    @test (@.. thread = true dest = src + 1) === dest
    @test Tuple(dest) == src .+ 1
end

@testset "Packed Boolean broadcasts" begin
    # All 63 bits share a word, even when the backend splits the indices.
    src = ones(Int, 63)
    expected = isodd.(src)
    packed_view = view(falses(65), 2:64)
    for dest in (falses(63), packed_view, reshape(packed_view, 3, 21))
        shaped_src = reshape(src, size(dest))
        shaped_expected = reshape(expected, size(dest))
        @test all(1:512) do _
            fill!(dest, false)
            result = @.. thread = true dest = isodd(shaped_src)
            result === dest && dest == shaped_expected
        end
    end
    @test all(1:512) do _
        result = @.. thread = true isodd(src)
        result isa BitVector && result == expected
    end
end

@testset "Threaded reference destinations" begin
    src = collect(1:80)
    expected = string.(src)
    worker_ids = zeros(Int, length(src))
    function record_worker(x)
        # Give workers time to start without yielding to another Julia task.
        Base.Libc.systemsleep(0.002)
        worker_ids[x] = Threads.threadid()
        return string(x)
    end
    for T in (String, Any)
        dest = Vector{T}(undef, length(src))
        fill!(worker_ids, 0)
        @test (@.. thread = true dest = record_worker(src)) === dest
        @test dest == expected
        @test Threads.nthreads() == 1 || length(unique(worker_ids)) > 1
    end
end
