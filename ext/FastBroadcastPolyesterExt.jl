module FastBroadcastPolyesterExt

using FastBroadcast: FastBroadcast, Serial, fast_materialize, fast_materialize!,
    _check_fast_materialize, _fast_materialize_block!, _view
using Base.Broadcast: Broadcasted, DefaultArrayStyle
using Polyester: batch

@inline function _batch_broadcast_fn((dst, last_dstaxes, bc, ndims), start, stop)
    r = @inbounds last_dstaxes[start:stop]
    if bc isa Broadcasted{<:DefaultArrayStyle}
        _fast_materialize_block!(dst, bc, r)
    else
        fast_materialize!(Serial(), _view(dst, r, ndims), _view(bc, r, ndims))
    end
    return nothing
end

Base.@propagate_inbounds function FastBroadcast.fast_materialize_threaded(
        backend::Val{:Polyester}, bc::Broadcasted{S}
    ) where {S}
    if S <: DefaultArrayStyle && S !== DefaultArrayStyle{0}
        return FastBroadcast.fast_materialize_threaded!(
            backend, similar(bc, Base.Broadcast.combine_eltypes(bc.f, bc.args)), bc
        )
    end
    return fast_materialize(Serial(), bc)
end

function FastBroadcast.fast_materialize_threaded!(::Val{:Polyester}, dst, bc::Broadcasted{S}) where {S}
    dstaxes = axes(dst)
    if S === DefaultArrayStyle{0} || isempty(dstaxes)
        return fast_materialize!(Serial(), dst, bc)
    end
    S <: DefaultArrayStyle && _check_fast_materialize(dst, bc)
    last_dstaxes = dstaxes[end]
    batch(
        _batch_broadcast_fn,
        (length(last_dstaxes), Threads.nthreads()),
        dst,
        last_dstaxes,
        bc,
        Val(length(dstaxes))
    )
    return dst
end

end
