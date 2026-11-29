@testset "Threaded assignment axes" begin
    src = [1, 2, 3, 4]
    @test (@.. thread = true src + 1) == src .+ 1
    vector_dest = similar(src)
    @test (@.. thread = true vector_dest = src + 1) == src .+ 1

    matrix_src = reshape(1:35, 5, 7)
    dest = fill(-1, 5)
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
    dest = zeros(Int, 0, 7)
    src = zeros(Int, 0, 8)
    @test_throws DimensionMismatch @.. thread = true dest = src + 1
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
    for dest in (falses(63), view(falses(65), 2:64))
        @test all(1:512) do _
            fill!(dest, false)
            result = @.. thread = true dest = isodd(src)
            result === dest && dest == expected
        end
    end
    @test all(1:512) do _
        result = @.. thread = true isodd(src)
        result isa BitVector && result == expected
    end
end
