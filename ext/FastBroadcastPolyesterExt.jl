module FastBroadcastPolyesterExt

using FastBroadcast: FastBroadcast, Serial, fast_materialize, fast_materialize!,
    _can_partition, _check_fast_materialize, _fast_materialize_block!, _view, use_fast_broadcast
using ArrayInterface: indices_do_not_alias
using Base.Broadcast: AbstractArrayStyle, Broadcasted
using Polyester: batch

# Preserve the array wrappers that encode broadcast axes for the block kernel.
# Polyester converts bare array and Broadcasted arguments to pointer arrays.
struct BroadcastOperands{D, B}
    dst::D
    bc::B
end

@inline function _batch_broadcast_fn((operands, last_dstaxes, ndims, fast), start, stop)
    (; dst, bc) = operands
    r = @inbounds last_dstaxes[start:stop]
    if fast isa Val{true}
        _fast_materialize_block!(dst, bc, r)
    else
        fast_materialize!(Serial(), _view(dst, r, ndims), _view(bc, r, ndims))
    end
    return nothing
end

Base.@propagate_inbounds function FastBroadcast.fast_materialize_threaded(
        backend::Val{:Polyester}, bc::Broadcasted{S}
    ) where {S}
    if use_fast_broadcast(S) && !(S <: AbstractArrayStyle{0})
        return FastBroadcast.fast_materialize_threaded!(
            backend, similar(bc, Base.Broadcast.combine_eltypes(bc.f, bc.args)), bc
        )
    end
    return fast_materialize(Serial(), bc)
end

function FastBroadcast.fast_materialize_threaded!(::Val{:Polyester}, dst, bc::Broadcasted{S}) where {S}
    dstaxes = axes(dst)
    # Dense arrays have independent slots even when their elements are references.
    independent_slots = dst isa Array || indices_do_not_alias(typeof(dst))
    if S <: AbstractArrayStyle{0} || isempty(dstaxes) || !independent_slots
        return fast_materialize!(Serial(), dst, bc)
    end
    last_dstaxes = dstaxes[end]
    ndims = Val(length(dstaxes))
    fast = use_fast_broadcast(S)
    if fast
        _check_fast_materialize(dst, bc)
        isempty(dst) && return dst
    elseif isempty(dst) || !_can_partition(bc, last_dstaxes, ndims)
        return fast_materialize!(Serial(), dst, bc)
    end
    batch(
        _batch_broadcast_fn,
        (length(last_dstaxes), Threads.nthreads()),
        BroadcastOperands(dst, bc),
        last_dstaxes,
        ndims,
        Val(fast)
    )
    return dst
end

end
