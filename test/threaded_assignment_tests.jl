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
