using FastBroadcast
using FixedSizeArrays  # loads FixedSizeArraysExt
using OhMyThreads  # loads FastBroadcastOhMyThreadsExt
using SparseArrays
using Test

x, y = [1, 2, 3, 4], [5, 6, 7, 8]
dst = zeros(Int, 4)
bc = Broadcast.Broadcasted(+, (Broadcast.Broadcasted(*, (x, y)), x, y, x, y, x, y))
bcref = copy(bc)
@test FastBroadcast.fast_materialize_threaded!(
    dst,
    bc,
) == bcref
@test FastBroadcast.fast_materialize!(
    FastBroadcast.Serial(),
    dst,
    bc,
) == bcref
dest = similar(bcref)
@test (@.. dest = (x * y) + x + y + x + y + x + y) == bcref
@test (@.. (x * y) + x + y + x + y + x + y) == bcref
@test (@.. thread = true dest .+= (x * y) + x + y + x + y + x + y) ≈ 2bcref
destwrap = [dest]
@test (@.. destwrap[end] .-= (x * y) + x + y + x + y + x + y) ≈ bcref
@test (@.. thread = true dest *= (x * y) + x + y + x + y + x + y) ≈ abs2.(bcref)

@test (@.. broadcast = false destwrap[end] = (x * y) + x + y + x + y + x + y) == bcref
@test (@.. broadcast = false (x * y) + x + y + x + y + x + y) == bcref
@test (@.. broadcast = false thread = true dest .+= (x * y) + x + y + x + y + x + y) ≈
    2bcref
@test (@.. broadcast = false dest .-= (x * y) + x + y + x + y + x + y) ≈ bcref
@test (@.. broadcast = false thread = true dest *= (x * y) + x + y + x + y + x + y) ≈
    abs2.(bcref)

nt = (x = x,)
@test (@.. (nt.x * y) + x + y + x * (3, 4, 5, 6) + y + x * (1,) + y + 3) ≈
    (@. (x * y) + x + y + x * (3, 4, 5, 6) + y + nt.x * (1,) + y + 3)
A = rand(4, 4)
@test (@.. A * y' + x) ≈ (@. A * y' + x)
@test (@.. A * transpose(y) + x) ≈ (@. A * transpose(y) + x)
Ashim = A[1:1, :]
@test_throws DimensionMismatch @.. Ashim * y' + x # test fallback
@test (@.. broadcast = true Ashim * y' + x) ≈ (@. Ashim * y' + x) # test fallback
Av = view(A, 1, :)
@test (@.. Av * y' + A) ≈ (@. Av * y' + A)
B = similar(A)
@.. B .= A
@test B == A
@.. A = 3
@test all(==(3), A)
@test (@.. 2 + 3 * 7 - cos(π)) === 24.0
foo(f, x) = f(x)
@test (@.. foo(abs2, x)) == abs2.(x)

a = [1, 2]
b = [3, 5]
c = 1
res = @.. @views a = c * b[1:2]
@test res == (@. @views a = c * b[1:2])
@test a === (@.. a)
@test (a .^ b) == (@.. a^b)
var".foo"(a) = a
@views @.. a = var".foo".(b[1:2]) .+ $abs2(c)
@views @.. thread = true a = var".foo".(b[1:2]) .+ $(abs2(c))
@test a == [4, 6]
@test (@.. x[2:3, 1] + a) == [6, 9]
r = copy(y)
@test (@.. r[3:4] += x[2:3, 1] + a) == [13, 17]
@test (@views @.. r[3:4] += x[2:3, 1] + a) == [19, 26]
@test (@.. @views r[3:4] += x[2:3, 1] + a) == [25, 35]
@test r == [5, 6, 25, 35]
@test (@.. r + r[end]) == [40, 41, 60, 70]

# Issue #89: fancy indexing on LHS must write through (not silently copy).
let temp = [0.0, 0.0], data = [1.0, 1.0]
    @.. temp[[2]] = data[[2]]
    @test temp == [0.0, 1.0]
    @.. temp[[1]] = data[[1]]
    @test temp == [1.0, 1.0]
end

let
    @.. x = y
    @test x == y
    z = [y[1]]
    @.. broadcast = true x = z
    @test all(==(only(z)), x)
end


Q = rand(5, 2)
k = 1
v = 100 .* rand(5)
d = 5
@.. @view(Q[:, k]) = v / d
@test Q ≈ hcat(v ./ d, @view(Q[:, 2]))

@testset "Range-indexed views" begin
    v = collect(1:6)
    dst = zeros(Int, 6)
    x = view(v, 2:5)
    y = view(dst, 1:4)
    @test (@.. y = x + 1) == x .+ 1
    @test dst == [3, 4, 5, 6, 0, 0]
    short = view(v, 2:3)
    @test_throws DimensionMismatch @.. y = short + 1

    A = reshape(collect(1:20), 4, 5)
    B = zero(A)
    X = view(A, :, 2:4)
    Y = view(B, :, 1:3)
    @test (@.. Y = X + 1) == X .+ 1

    xrow = view(A, 2, 1:3)
    yrow = view(B, 1, 2:4)
    @test (@.. yrow = xrow * 2) == xrow .* 2

    empty_src = view(A, 2:1, :)
    empty_dst = view(B, 2:1, :)
    @test (@.. empty_dst = empty_src + 1) === empty_dst
    @test isempty(empty_dst)

    row = view(transpose(v), :, 1:3)
    @test (@.. Y = X + row) == X .+ row
end

@testset "Sparse" begin
    x = sparse([1, 2, 0, 4])
    y = sparse([1, 0, 0, 4])
    res = @.. x + y
    @test res isa SparseVector
    @test res == (@. x + y)
    res = @.. y = x + y
    @test res isa SparseVector
    @test res == [2, 2, 0, 8]
    res = @.. x = x + y
    @test res isa SparseVector
    @test res == [3, 4, 0, 12]
    z = sparse([1])
    @.. broadcast = true x = z
    @test all(isone, x)
end
let
    N = 4
    A = randn(N, N)
    C = similar(A)
    d = rand(N)
    dt = transpose(d)  # could also use permutedims, same problem
    @.. thread = true broadcast = false C = A * dt
    @test C ≈ A .* dt
    @test_throws DimensionMismatch @.. broadcast = false A * [1.0]
end
@test FastBroadcast.indices_do_not_alias(typeof(view(fill(0, 10), 1:4)))

@testset "Runtime threading dispatch" begin
    x2, y2 = [1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]
    expected = @. x2 + y2
    for threadopt in (false, true)
        dst_rt = similar(x2)
        @.. thread = threadopt dst_rt = x2 + y2
        @test dst_rt == expected
    end
end

@testset "Threaded blocks" begin
    # The threaded path splits the last axis into blocks and runs the serial kernel on
    # the block's indices into the original arrays; every layout the serial path handles
    # must give the same result.
    A = rand(5, 7)
    B = rand(5, 7)
    v = rand(5)
    wt = transpose(rand(7))
    C = similar(A)
    @test (@.. thread = true C = A * B + sin(A)) == (@.. A * B + sin(A))
    @test (@.. thread = true C = A + v) == A .+ v                      # Cartesian path
    @test (@.. thread = true C = A + wt) == A .+ wt
    @test (@.. thread = true C = 2A + 1) == 2A .+ 1
    @test (@.. thread = true A + v) == A .+ v                          # out of place
    @test (@.. thread = true C = A) == A
    @test (@.. thread = true @view(C[:, 2:3]) = @view(A[:, 2:3]) + 1) == A[:, 2:3] .+ 1
    T = rand(3, 4, 5)
    U = similar(T)
    @test (@.. thread = true U = T + abs2(T)) == T .+ abs2.(T)
    @test (@.. thread = true U = T + v[1:3]) == T .+ v[1:3]
    x = rand(3)                                                       # 1-D, few elements
    @test (@.. thread = true x = x * 2) == x
    y = similar(x)
    @test (@.. thread = true y = exp(x)) == exp.(x)
    M = rand(10, 1)                                                   # last axis of length 1
    @test (@.. thread = true M = M + 1) == M
    d0 = fill(0.0)                                                    # 0-dimensional
    @test (@.. thread = true d0 = 1.0 + 2.0)[] == 3.0
    w = rand(7)
    @test_throws DimensionMismatch @.. thread = true C = A + w
    @test_throws DimensionMismatch @.. thread = true C = A + rand(5, 8)
    sx = sparse([1, 2, 0, 4])                                         # non-default style
    sy = sparse([1, 0, 0, 4])
    @test (@.. thread = true sy = sx + sy) == [2, 2, 0, 8]
end

let ex = macroexpand(
        @__MODULE__,
        :(@.. broadcast = false @view(J[idxs]) = @view(J[idxs]) - inv_alpha),
    )
    @test Base.Meta.isexpr(ex, :call)
    @test ex.args[1] === FastBroadcast.fast_materialize!
end
let v = rand(8), A = rand(4, 2), V = rand(8, 1), a = similar(v), b = similar(v)
    @test (@. a = V) == (@.. b = V)
    @test (@. a += V) == (@.. b += V)
    @test_throws DimensionMismatch @.. a = A
    @test_throws DimensionMismatch @.. a += A
end

@testset "OhMyThreads error hint (issue #91)" begin
    # Run a fresh Julia process that loads FastBroadcast without OhMyThreads,
    # trigger `@.. thread=true`, and check that the MethodError shows a hint
    # pointing the user to `using OhMyThreads`.
    script = """
        push!(LOAD_PATH, $(repr(dirname(Base.active_project()))))
        using FastBroadcast
        @assert Base.get_extension(FastBroadcast, :FastBroadcastOhMyThreadsExt) === nothing
        xs = [1.0, 2.0, 3.0]
        try
            @.. thread=true sin(xs)
            error("expected MethodError but call succeeded")
        catch err
            err isa MethodError || rethrow()
            io = IOBuffer()
            Base.showerror(io, err)
            msg = String(take!(io))
            occursin("using OhMyThreads", msg) || error("hint missing:\\n" * msg)
        end
    """
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`
    @test success(pipeline(cmd; stdout = stdout, stderr = stderr))
end

@testset "FixedSizeArrays (issue #126)" begin
    style(x) = typeof(Base.BroadcastStyle(typeof(x)))

    x, y, z = FixedSizeVector(zeros(4)), FixedSizeVector(rand(4)), FixedSizeVector(rand(4))
    @test FastBroadcast.use_fast_broadcast(style(x))
    @test (@.. x = y + 0.5 * z) == y .+ 0.5 .* z
    @test (@.. thread = true x = y - z) == y .- z

    # mixed with `Array`s
    v = rand(4)
    @test (@.. x = y * v) == y .* v
    w = zeros(4)
    @test (@.. w = y + v) == y .+ v

    # out-of-place
    r = @.. y + 2 * z
    @test r isa FixedSizeVector{Float64}
    @test r == y .+ 2 .* z
    r = @.. thread = true y + 2 * z
    @test r isa FixedSizeVector{Float64}
    @test r == y .+ 2 .* z

    # matrices, including broadcasting of vectors and transposed vectors
    A, B = FixedSizeMatrix(zeros(3, 4)), FixedSizeMatrix(rand(3, 4))
    c, d = FixedSizeVector(rand(3)), transpose(FixedSizeVector(rand(4)))
    @test (@.. A = B + c * d) == B .+ c .* d
    @test (@.. B * c) == B .* c

    # as for `Array`s, dynamic broadcasts are not supported
    @test_throws DimensionMismatch @.. A = B + FixedSizeMatrix(rand(1, 4))
    @test_throws DimensionMismatch @.. x = A

    # zero-dimensional broadcasts are materialized to a scalar, as in Base, and
    # computed only once, as for zero-dimensional `Array`s
    for a0 in (fill(2.0), FixedSizeArray(fill(2.0)))
        @test FastBroadcast.use_fast_broadcast(style(a0))
        ncalls = Ref(0)
        g(a) = (ncalls[] += 1; a + 1)
        @test (@.. g(a0)) === g.(a0) === 3.0
        ncalls[] = 0
        @test (@.. x = g(a0)) == fill(3.0, 4)
        @test ncalls[] == 1
        ncalls[] = 0
        @test (@.. x = y + 2 * g(a0)) == y .+ 6
        @test ncalls[] == 1
        @test (@.. a0 = y[1] + 1)[] == y[1] + 1
    end
end

# Array type with a broadcast style that has no fast path; counts how often a
# broadcast is materialized into a whole `CountingArray`.
struct CountingArray{T, N, A <: AbstractArray{T, N}} <: AbstractArray{T, N}
    data::A
    ncopies::Base.RefValue{Int}
end
CountingArray(data) = CountingArray(data, Ref(0))
Base.size(a::CountingArray) = size(a.data)
Base.getindex(a::CountingArray, i::Int...) = a.data[i...]
Base.setindex!(a::CountingArray, v, i::Int...) = (a.data[i...] = v)
struct CountingStyle{N} <: Base.Broadcast.AbstractArrayStyle{N} end
CountingStyle{M}(::Val{N}) where {M, N} = CountingStyle{N}()
Base.BroadcastStyle(::Type{<:CountingArray{T, N}}) where {T, N} = CountingStyle{N}()
function Base.copyto!(dst::CountingArray, bc::Broadcast.Broadcasted{<:CountingStyle})
    dst.ncopies[] += 1
    copyto!(dst.data, Broadcast.Broadcasted{Nothing}(bc.f, bc.args, bc.axes))
    return dst
end

@testset "Threaded broadcast without fast path (issue #133)" begin
    x = CountingArray(zeros(100))
    y = CountingArray(rand(100))
    @test !FastBroadcast.use_fast_broadcast(typeof(Base.BroadcastStyle(typeof(x))))
    for threadopt in (false, true, Serial(), Threaded())
        x.ncopies[] = 0
        @.. thread = threadopt x = 0.5 * x + y
        @test x.ncopies[] == 1
    end
    @test x.data ≈ 1.875 .* y.data
end
