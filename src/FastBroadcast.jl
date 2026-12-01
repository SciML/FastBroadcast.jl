module FastBroadcast

using Base: Fix1
using Base.Broadcast: Broadcasted, materialize, materialize!

using ArrayInterface: indices_do_not_alias, flatten_tuples
using LinearAlgebra: Adjoint, Transpose

export @.., Threaded, Serial

"""
    Threaded()

Threading dispatch type for `@..`. When passed as `thread = Threaded()`,
enables multithreaded broadcasting on the persistent worker team of
[ThreadTeams.jl](https://github.com/vchuravy/ThreadTeams.jl) (OhMyThreads.jl's
`tforeach` with the `TeamScheduler`). Using a type instead of `true` allows
compile-time dispatch and prevents invalidations when ThreadTeams is loaded
(the `Serial` code path never references threaded methods).
Polyester also enables threading when loaded on its own.

# Example
```julia
using FastBroadcast, ThreadTeams

destination = zeros(3)
source = [1, 2, 3]
@.. thread = Threaded() destination = source + 1
```
"""
struct Threaded end

"""
    Serial()

Threading dispatch type for `@..`. When passed as `thread = Serial()`,
uses serial broadcasting (the default). Using a type instead of `false`
allows compile-time dispatch.

# Example
```julia
using FastBroadcast

destination = zeros(3)
source = [1, 2, 3]
@.. thread = Serial() destination = source + 1
```
"""
struct Serial end

@inline function to_tup(::Val{M}, i::CartesianIndex{N}) where {M, N}
    return if M < N
        ntuple(Fix1(getindex, Tuple(i)), Val(M))
    elseif M == N
        Tuple(i)
    else # M > N
        (Tuple(i)..., ntuple(one, Val(M - N))...)
    end
end

@inline _rall(x::Tuple{}) = true
@inline _rall(x::Tuple{Vararg{Bool}}) = first(x) && _rall(Base.tail(x))

@inline _rany(x::Tuple{}) = false
@inline _rany(x::Tuple{Vararg{Bool}}) = (first(x)) || _rany(Base.tail(x))

@inline _rmap(f, ::Tuple{}) = ()
@inline _rmap(f, x::Tuple{X}) where {X} = (@inline(f(only(x))),)
@inline _rmap(f, x::Tuple{X, Y, Vararg}) where {X, Y} = (
    @inline(f(first(x))), _rmap(f, Base.tail(x))...,
)

@inline _rmap(f, ::Tuple{}, ::Tuple{}) = ()
@inline _rmap(f, a::Tuple{A}, x::Tuple{X}) where {A, X} = (@inline(f(only(a), only(x))),)
@inline _rmap(f, a::Tuple{A, B, Vararg}, x::Tuple{X, Y, Vararg}) where {A, B, X, Y} = (
    @inline(f(first(a), first(x))), _rmap(f, Base.tail(a), Base.tail(x))...,
)
@inline _rmap(
    f,
    a::Tuple{A, B, Vararg},
    m::Tuple{M, N, Vararg},
    x::Tuple{X, Y, Vararg}
) where {A, B, M, N, X, Y} = (
    @inline(f(first(a), first(m), first(x))),
    _rmap(f, Base.tail(a), Base.tail(m), Base.tail(x))...,
)

struct SingularAxis
end
function axismatch(ax1, ax2)
    ax1 isa SingularAxis && return true
    ax2 isa SingularAxis && return true
    return length(ax1) == length(ax2)
end

const VecAdjTrans = Union{Transpose{T, M}, Adjoint{T, M}} where {T, M <: AbstractVector}
semi_static_axes(A) = Base.axes(A)
semi_static_axes(A::VecAdjTrans) = (SingularAxis(), only(semi_static_axes(parent(A))))
semi_static_axes(A::Tuple{T}) where {T} = (SingularAxis(),)
function semi_static_axes(S::SubArray)
    parent_axes = semi_static_axes(parent(S))
    return flatten_tuples(_rmap(singularize_singular_slice, parent_axes, S.indices))
end
function singularize_singular_slice(parent_ax, ax)
    return ax isa Integer ? () : ax isa Base.Slice ? parent_ax : ax
end

check_no_dyn_broadcast(::Union{Number, Base.RefValue}, ::Tuple{Vararg{Any, N}}) where {N} = true
@inline function check_no_dyn_broadcast(B, ax::Tuple{Vararg{Any, N}}) where {N}
    bx = semi_static_axes(B)
    MN = min(length(ax), length(bx))
    for d in (MN + 1):length(bx)
        b = bx[d]
        (b isa SingularAxis || length(b) == 1) || return false
    end
    subax = ntuple(Fix1(Base.getindex, ax), Val(MN))
    subbx = ntuple(Fix1(Base.getindex, bx), Val(MN))
    return _rall(_rmap(axismatch, subax, subbx))
end

Base.@constprop :none @inline function check_no_dyn_broadcast(bc::Broadcasted, ax::Tuple{Vararg{Any, N}}) where {N}
    return _rall(_rmap(check_no_dyn_broadcast, bc.args, ntuple(Returns(ax), Val(length(bc.args)))))
end

broadcast_islinear(::Union{Number, Base.RefValue}, ::Tuple{Vararg{Any, N}}) where {N} = false
function broadcast_islinear(::Tuple{Vararg{Any, M}}, ::Tuple{Vararg{Any, N}}) where {M, N}
    return M != 1
end

function broadcast_islinear(B, ax::Tuple{Vararg{Any, N}}) where {N}
    bx = semi_static_axes(B)
    return if (IndexStyle(typeof(B)) === IndexLinear()) && length(bx) == N
        _rany(_rmap(isequal(SingularAxis()), bx))
    else
        true
    end
end

function broadcast_islinear(bc::Broadcasted, ax::Tuple{Vararg{Any, N}}) where {N}
    return _rany(_rmap(broadcast_islinear, bc.args, ntuple(Returns(ax), Val(length(bc.args)))))
end

@inline _fastindex(b::Number, _) = b
@inline _fastindex(b::Tuple{X}, _) where {X} = only(b)
@inline _fastindex(b::Base.RefValue, _) = b[]
@inline _fastindex(b::Tuple{X, Y, Vararg}, i) where {X, Y} = @inbounds b[i]
Base.@constprop :none @inline _fastindex(b::Broadcasted, i) = b.f(_rmap(_fastindex, b.args, ntuple(Returns(i), length(b.args)))...)
@inline function _fastindex(A, i)
    i isa Int && return @inbounds A[i]
    axs = semi_static_axes(A)
    inds = _rmap(axs, to_tup(Val(length(axs)), i)) do ax, j
        ax isa SingularAxis ? 1 : j
    end
    return @inbounds A[inds...]
end

# The kernels: `dst[i] = bc[i]` for every `i` in `inds`, the linear indices or the
# `CartesianIndices` of the whole of `dst`, or of a block of it (see
# `_fast_materialize_block!`).
@inline function _materialize_inds!(dst, ::Val{true}, bc::Broadcasted, inds)
    @simd ivdep for i in inds
        @inbounds dst[i] = _fastindex(bc, i)
    end
    return dst
end
@inline function _materialize_inds!(dst, ::Val{false}, bc::Broadcasted, inds)
    for i in inds
        @inbounds dst[i] = _fastindex(bc, i)
    end
    return dst
end
@inline __fast_materialize!(dst, noalias::Val, bc::Broadcasted, ::Val{false}) =
    _materialize_inds!(dst, noalias, bc, eachindex(dst))
@inline __fast_materialize!(dst, noalias::Val, bc::Broadcasted, ::Val{true}) =
    _materialize_inds!(dst, noalias, bc, CartesianIndices(dst))

@inline function _check_fast_materialize(dst, bc::Broadcasted)
    _no_dyn_broadcast = check_no_dyn_broadcast(bc, semi_static_axes(dst))
    @boundscheck _no_dyn_broadcast || throw(
        DimensionMismatch("Some axes are not equal, or feature a dynamic broadcast!"),
    )
    return nothing
end

# Constants in a `Broadcasted` cannot change these result types, but each distinct
# constant set would be const-propagated again; the inlined code is the same without it.
Base.@constprop :none @inline function _fast_materialize!(dst, ::Val{NOALIAS}, bc::Broadcasted) where {NOALIAS}
    _check_fast_materialize(dst, bc)
    _islinear = broadcast_islinear(bc, semi_static_axes(dst))
    __fast_materialize!(dst, Val(NOALIAS), bc, Val(_islinear))
    return dst
end

# The indices of the block of `dst` whose last-axis indices are `r`. In linear indexing
# the block is contiguous (column-major), so it is a `UnitRange`.
@inline function _block_indices(dst, ::Val{false}, r)
    ax = axes(dst)
    (isempty(r) || any(isempty, ax)) && return 1:0
    L = LinearIndices(dst)
    lo = @inbounds L[map(first, Base.front(ax))..., first(r)]
    hi = @inbounds L[map(last, Base.front(ax))..., last(r)]
    return lo:hi
end
@inline _block_indices(dst, ::Val{true}, r) = CartesianIndices((Base.front(axes(dst))..., r))

"""
    _fast_materialize_block!(dst, bc, r)

Materialize `bc` into the block of `dst` whose indices in the last axis are `r`, without
checking the axes (the caller does so once with `_check_fast_materialize`). This is what
the threaded path runs per chunk: the original arrays are indexed with the block's linear
or Cartesian indices using the serial kernel.
"""
@inline function _fast_materialize_block!(dst::A, bc::Broadcasted, r) where {A}
    _islinear = Val(broadcast_islinear(bc, semi_static_axes(dst)))
    _materialize_inds!(dst, Val(indices_do_not_alias(A)), bc, _block_indices(dst, _islinear, r))
    return dst
end

"""
    use_fast_broadcast(::Type{<:Base.Broadcast.BroadcastStyle})::Bool

Whether `@..` evaluates a broadcast with the given style on its fast path rather than
falling back to `Base.Broadcast.materialize`/`materialize!`.

Defaults to `true` only for `DefaultArrayStyle`. Array types with a custom broadcast
style that only controls the type of the output (e.g. `FixedSizeArray`) can opt in,
provided that their elements can be read and written elementwise with
`getindex`/`setindex!` and that `similar(bc, T)` returns a suitable destination.
As in Base, broadcasts with a style `<: AbstractArrayStyle{0}` are materialized to a
scalar, which is computed only once.
"""
use_fast_broadcast(_) = false
use_fast_broadcast(::Type{<:Base.Broadcast.DefaultArrayStyle}) = true

# Legacy 4-arg fallback (old API compat)
fast_materialize!(_, _, dst, x) = dst .= x

# Serial dispatch — the primary path. Never references fast_materialize_threaded!,
# so loading ThreadTeams cannot invalidate any code compiled via Serial.
@inline fast_materialize!(::Serial, dst, x::Number) = fill!(dst, x)
@inline function fast_materialize!(::Serial, dst, x::AbstractArray)
    Base.Broadcast.check_broadcast_shape(size(dst), size(x))
    return copyto!(dst, x)
end
@inline fast_materialize!(::Serial, dst, x) = dst .= x

Base.@propagate_inbounds function fast_materialize!(
        ::Serial, dst::A, bc::Broadcasted{S}
    ) where {S, A}
    return if use_fast_broadcast(S)
        if S <: Base.Broadcast.AbstractArrayStyle{0}
            fill!(dst, bc[1])
        else
            _fast_materialize!(dst, Val(indices_do_not_alias(A)), bc)
        end
    else
        materialize!(dst, bc)
    end
end

Base.@propagate_inbounds function fast_materialize(
        ::Serial, bc::Broadcasted{S}
    ) where {S}
    return if use_fast_broadcast(S)
        if S <: Base.Broadcast.AbstractArrayStyle{0}
            only(bc)
        else
            fast_materialize!(
                Serial(),
                similar(bc, Base.Broadcast.combine_eltypes(bc.f, bc.args)),
                bc
            )
        end
    else
        materialize(bc)
    end
end
fast_materialize(::Serial, @nospecialize(x)) = x

# Threaded dispatch — delegates to extension-defined methods for Broadcasted,
# falls back to serial for non-broadcast assignments (threading overhead not worth it)
@inline fast_materialize!(::Threaded, dst, bc::Broadcasted) = fast_materialize_threaded!(dst, bc)
@inline fast_materialize!(::Threaded, dst, x) = dst .= x
@inline fast_materialize(::Threaded, bc::Broadcasted) = fast_materialize_threaded(bc)
@inline fast_materialize(::Threaded, x) = x

# Bool backward compat: runtime branch
fast_materialize!(t::Bool, dst, bc) = t ? fast_materialize!(Threaded(), dst, bc) : fast_materialize!(Serial(), dst, bc)
fast_materialize(t::Bool, bc) = t ? fast_materialize(Threaded(), bc) : fast_materialize(Serial(), bc)


@inline _view(A::AbstractArray{<:Any, N}, r, ::Val{N}) where {N} = view(
    A, ntuple(_ -> :, N - 1)..., r
)
@inline _view(A::AbstractArray, r, ::Val) = A
@inline _view(x, r, ::Val) = x
@inline __view(t::Tuple{T}, r, ::Val{N}) where {T, N} = (_view(first(t), r, Val(N)),)
@inline __view(t::Tuple{T, Vararg}, r, ::Val{N}) where {T, N} = (
    _view(first(t), r, Val(N)), __view(Base.tail(t), r, Val(N))...,
)
@inline function _view(
        bc::Base.Broadcast.Broadcasted{<:Base.Broadcast.AbstractArrayStyle{N}, Nothing},
        r,
        ::Val{N}
    ) where {N}
    return Base.Broadcast.Broadcasted(bc.f, __view(bc.args, r, Val(N)))
end
@inline _view(bc::Base.Broadcast.Broadcasted{<:Base.Broadcast.AbstractArrayStyle}, _, ::Val{N}) where {N} = bc
@inline _view(t::Tuple{Vararg{AbstractRange, N}}, r, ::Val{N}) where {N} = (Base.front(t)..., r)

# A view of a block must slice every operand that varies along the split axis.
@inline _can_partition(_, _, ::Val) = true
@inline _can_partition(A::AbstractArray{<:Any, N}, ax, ::Val{N}) where {N} = axes(A, N) == ax
@inline _can_partition(t::Tuple, _, ::Val{1}) = length(t) == 1
@inline _can_partition(::Broadcasted, _, ::Val) = false
@inline function _can_partition(
        bc::Broadcasted{<:Base.Broadcast.AbstractArrayStyle{N}, Nothing}, ax, vn::Val{N}
    ) where {N}
    return all(arg -> _can_partition(arg, ax, vn), bc.args)
end

"""
    fast_materialize_threaded(bc)

Threaded version of `fast_materialize`. Load ThreadTeams.jl or Polyester.jl to enable
threading. ThreadTeams takes precedence when both packages are loaded.
"""
# The ThreadTeams extension defines more specific methods for `Broadcasted`.
@inline fast_materialize_threaded(bc) = fast_materialize_threaded(Val(:Polyester), bc)

"""
    fast_materialize_threaded!(dst, bc)

Threaded in-place version of `fast_materialize!`. Load ThreadTeams.jl or Polyester.jl
to enable threading. ThreadTeams takes precedence when both packages are loaded.
"""
@inline fast_materialize_threaded!(dst, bc) = fast_materialize_threaded!(Val(:Polyester), dst, bc)

function __init__()
    return Base.Experimental.register_error_hint(MethodError) do io, exc, _argtypes, _kwargs
        if exc.f === fast_materialize_threaded || exc.f === fast_materialize_threaded!
            if Base.get_extension(@__MODULE__, :FastBroadcastThreadTeamsExt) === nothing &&
                    Base.get_extension(@__MODULE__, :FastBroadcastPolyesterExt) === nothing
                print(
                    io,
                    "\n\n`@.. thread=true` (and `FastBroadcast.fast_materialize_threaded`/",
                    "`fast_materialize_threaded!`) requires a threading backend. ",
                    "Run `using ThreadTeams` or `using Polyester` to load one."
                )
            end
        end
    end
end


_dim0(_) = false
_dim0(::Base.Broadcast.Broadcasted{S}) where {S} = use_fast_broadcast(S) && S <: Base.Broadcast.AbstractArrayStyle{0}
@inline function _broadcasted(f::F, args...) where {F}
    bc = Base.Broadcast.broadcasted(f, args...)
    return _dim0(bc) ? only(bc) : bc
end
@inline _broadcasted(::Colon, arg0, arg1) = arg0:arg1
@inline _broadcasted(::typeof(Base.maybeview), args...) = begin
    Base.maybeview(args...)
end

function _view!(ex::Expr)
    r = Expr(:ref)
    r.args = ex.args
    ex.head = :macrocall
    # `maybeview` doesn't return a `Broadcasted` object
    ex.args = Any[Symbol("@views"), Base.LineNumberNode(@__LINE__, @__FILE__), r]
    return nothing
end

@inline function literal_pow(x, ::Val{N}) where {N}
    if N == 0
        return one(x)
    elseif N == 1
        return x
    elseif N < 0
        return inv(literal_pow(x, Val(-N)))
    end
    p = N
    tz = trailing_zeros(p) + 1
    p >>= tz
    for _ in 1:(tz - 1)
        @fastmath x *= x
    end
    y = x
    @fastmath while p != 0
        tz = trailing_zeros(p) + 1
        p >>= tz
        for _ in 1:tz
            x *= x
        end
        y *= x
    end
    return y
end


function _fb_macro!(ex::Expr, threadarg, broadcastarg)
    ops = (:(+), :(-), :(*), :(/), :(\), :(÷), :(&), :(|), :(⊻), :(>>), :(>>>), :(<<), :(^))
    if Meta.isexpr(ex, :(.)) && length(ex.args) == 2
        args = ex.args[2]
        args isa QuoteNode && return
        resize!(ex.args, 1)
        ex.head = :call
        append!(ex.args, args.args)
    elseif Meta.isexpr(ex, :macrocall, 3) && ex.args[1] === Symbol("@view")
        ex3 = ex.args[3]
        ex.head = ex3.head
        ex.args = ex3.args
    end
    skip = 0
    if Meta.isexpr(ex, :call)
        if Meta.isexpr(ex.args[1], :($))
            ex.args[1] = only(ex.args[1].args)
            return
        elseif ex.args[1] == :(:)
            return
        end
        pushfirst!(ex.args, _broadcasted)
        fun = ex.args[2]
        ind = Base.findfirst(
            ==(fun),
            (
                Symbol(".+"),
                Symbol(".-"),
                Symbol(".*"),
                Symbol("./"),
                Symbol(".\\"),
                Symbol(".÷"),
                Symbol(".&"),
                Symbol(".|"),
                Symbol(".⊻"),
                Symbol(".>>"),
                Symbol(".>>>"),
                Symbol(".<<"),
                Symbol(".^"),
            )
        )
        if ind !== nothing
            ex.args[2] = fun = ops[ind]
        end
        if fun === :(^) && length(ex.args) == 4 && (p = ex.args[4]; p isa Int)
            ex.args[2] = literal_pow
            ex.args[4] = Val(p)
        end
    elseif Meta.isexpr(ex, :(=))
        ex.head = :call
        if broadcastarg
            pushfirst!(ex.args, materialize!)
        elseif threadarg === true
            pushfirst!(ex.args, fast_materialize!)
            insert!(ex.args, 2, Threaded())
        elseif threadarg === false
            pushfirst!(ex.args, fast_materialize!)
            insert!(ex.args, 2, Serial())
        else
            # Runtime threading variable: dispatch via fast_materialize!(threadval, dst, bc)
            pushfirst!(ex.args, fast_materialize!)
            insert!(ex.args, 2, threadarg)
        end
        a4 = ex.args[end]
        if Meta.isexpr(a4, :ref)
            _view!(a4)
            # Also wrap a `:ref` LHS in `@views` so fancy/range indexed assignment
            # writes to the underlying array. Otherwise `temp[diff] = data[diff]`
            # passes a `getindex` copy as dst and silently drops the write.
            a3 = ex.args[end - 1]
            if Meta.isexpr(a3, :ref)
                _view!(a3)
            end
            skip = length(ex.args)
        end
    elseif Meta.isexpr(ex, :($), 1)
        if (exarg = only(ex.args); exarg isa Expr)
            ex.head = exarg.head
            ex.args = exarg.args
            return
        end
    elseif Meta.isexpr(ex, :ref)
        return _view!(ex)
    elseif Meta.isexpr(ex, :let)
        skip = 1
    else
        ind = Base.findfirst(
            ==(ex.head),
            (
                :(+=),
                :(-=),
                :(*=),
                :(/=),
                :(\=),
                :(÷=),
                :(&=),
                :(|=),
                :(⊻=),
                :(>>=),
                :(>>>=),
                :(<<=),
                :(^=),
            )
        )
        if ind !== nothing
            op = ops[ind]
            # x op= f(args...) -> x = op(x, f(args...))
            @assert length(ex.args) == 2
            ex.args[2] = Expr(:call, op, ex.args[1], ex.args[2])
            ex.head = :(=)
            return _fb_macro!(ex, threadarg, broadcastarg)
        end
    end
    for i in (1 + skip):length(ex.args)
        x = ex.args[i]
        x isa Expr && _fb_macro!(x, threadarg, broadcastarg)
    end
    return
end

function fb_macro!(ex::Expr, threadarg, broadcastarg)
    iscall = Meta.isexpr(ex, :call)
    _fb_macro!(ex, threadarg, broadcastarg)
    if iscall
        ex = Expr(:call, ex)
        if broadcastarg
            pushfirst!(ex.args, materialize)
        elseif threadarg === true
            pushfirst!(ex.args, fast_materialize)
            insert!(ex.args, 2, Threaded())
        elseif threadarg === false
            pushfirst!(ex.args, fast_materialize)
            insert!(ex.args, 2, Serial())
        else
            # Runtime threading variable: dispatch via fast_materialize(threadval, bc)
            pushfirst!(ex.args, fast_materialize)
            insert!(ex.args, 2, threadarg)
        end
    end
    return esc(ex)
end

"""
    @.. [thread = false] [broadcast = false] expr

`@..` turns `expr` into a broadcast-like expression, similar to `@.`.
It additionally provides two optional keyword arguments:

- thread: Defaults to `false`. Controls multithreading via ThreadTeams.jl
    (OhMyThreads.jl's `tforeach` on ThreadTeams' `TeamScheduler`).
    Accepts `Serial()`, `Threaded()`, `false`, or `true`. Using the type-based
    `Serial()`/`Threaded()` is preferred as it enables compile-time dispatch and
    avoids invalidations when ThreadTeams is loaded. Requires `using ThreadTeams`
    or `using Polyester` for threaded execution. ThreadTeams takes precedence when
    both packages are loaded.
    This only works if broadcast=false.
- broadcast: Defaults to `false`. If `true`, it will broadcast axes with dynamic
    runtime sizes of `1` to larger sizes, if `false` only sizes known to be `1`
    at compile time will be supported, i.e. axes such that
    `ArrayInterface.known_length(typeof(semi_static_axes(x,i))) == 1` will
    be broadcast. Note that this differs from base broadcasting, in that
    base broadcasting only supports `broadcast=true`.

# Example
```julia
using FastBroadcast

destination = zeros(3)
source = [1, 2, 3]
@.. destination = 2source + 1
```
"""
macro (..)(ex)
    ex isa Expr || return esc(ex)
    return fb_macro!(ex, false, false)
end

function __process_kwarg(kwarg)
    return kwarg.args[2]
end
function _validate_kwarg(kwarg)
    @assert Meta.isexpr(kwarg, :(=), 2)
    argname = kwarg.args[1]
    @assert (argname === :thread) || (argname === :broadcast)
    return argname === :thread
end
function _process_kwarg(kwarg, threadarg = false, broadcastarg = false)
    if _validate_kwarg(kwarg)
        return __process_kwarg(kwarg), broadcastarg
    else
        return threadarg, __process_kwarg(kwarg)
    end
end

macro (..)(kwarg, ex)
    threadarg, broadcastarg = _process_kwarg(kwarg)
    return fb_macro!(ex, threadarg, broadcastarg)
end
macro (..)(kwarg0, kwarg1, ex)
    threadarg, broadcastarg = _process_kwarg(kwarg0)
    threadarg, broadcastarg = _process_kwarg(kwarg1, threadarg, broadcastarg)
    return fb_macro!(ex, threadarg, broadcastarg)
end


let # we could check `hasfield(Method, :recursion_relation)`, but I'd rather see an error if things change
    dont_limit = Returns(true)
    for f in (
            check_no_dyn_broadcast,
            broadcast_islinear,
            semi_static_axes,
            __view,
            _view,
            _rall,
            _rany,
            _rmap,
            _fastindex,
        )
        for m in methods(f)
            m.recursion_relation = dont_limit
        end
    end
end

using PrecompileTools: @compile_workload, @setup_workload

@setup_workload begin
    @compile_workload begin
        source = [1.0, 2.0, 3.0]
        destination = similar(source)
        @.. destination = source + 1
        @.. thread = Serial() destination = 2source + 1
        result = @.. source + 1
        result
    end
end

end
