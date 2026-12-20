module FastBroadcastOhMyThreadsExt

using FastBroadcast: FastBroadcast, Serial, fast_materialize!, _view,
    _check_fast_materialize, _fast_materialize_block!
using Base.Broadcast: Broadcasted, DefaultArrayStyle, materialize, materialize!
using OhMyThreads: TeamScheduler, tforeach, index_chunks

# The last axis of `dst` is split into one contiguous chunk per thread of the `:default`
# pool (fewer when the axis is short). The chunks run with OhMyThreads' `TeamScheduler`, on
# the persistent worker team of ThreadTeams.jl: chunk 1 on the calling task, the others on
# the sticky worker tasks. Inside another loop of the team the chunks run serially.
#
# For `DefaultArrayStyle`, a chunk is materialized by the serial kernel over the block's
# indices into the original arrays (`_fast_materialize_block!`). Other styles that opt into
# the fast path (`use_fast_broadcast`) are materialized serially on views of the chunk.
# Styles without the fast path are not split at all: `Base.materialize!` gets the whole
# broadcast (#133).
struct BlockBroadcast{D, A, B}
    dst::D
    ldstaxes::A
    bc::B
end
@inline function (cb::BlockBroadcast)(idx)
    r = @inbounds cb.ldstaxes[idx]
    _fast_materialize_block!(cb.dst, cb.bc, r)
    return nothing
end

struct ViewBroadcast{D, A, B, N}
    dst::D
    ldstaxes::A
    bc::B
    VN::Val{N}
end
@inline function (cb::ViewBroadcast)(idx)
    r = @inbounds cb.ldstaxes[idx]
    fast_materialize!(Serial(), _view(cb.dst, r, cb.VN), _view(cb.bc, r, cb.VN))
    return nothing
end

Base.@propagate_inbounds function FastBroadcast.fast_materialize_threaded(
        bc::Broadcasted{S}
    ) where {S}
    return if FastBroadcast.use_fast_broadcast(S)
        if S <: Base.Broadcast.AbstractArrayStyle{0}
            only(bc)
        else
            FastBroadcast.fast_materialize_threaded!(
                similar(bc, Base.Broadcast.combine_eltypes(bc.f, bc.args)),
                bc
            )
        end
    else
        materialize(bc)
    end
end

function FastBroadcast.fast_materialize_threaded!(dst, bc::Broadcasted{S}) where {S}
    # Styles without the fast path (e.g. GPU arrays) are materialized as a whole:
    # splitting them into views can be slow and triggers unaliasing copies (#133).
    FastBroadcast.use_fast_broadcast(S) || return materialize!(dst, bc)
    dstaxes = axes(dst)
    if S <: Base.Broadcast.AbstractArrayStyle{0} || length(dstaxes) == 0
        return fast_materialize!(Serial(), dst, bc)
    end
    last_dstaxes = dstaxes[end]
    n = clamp(length(last_dstaxes), 1, Threads.threadpoolsize(:default))
    if S <: DefaultArrayStyle
        _check_fast_materialize(dst, bc)
        tforeach(
            BlockBroadcast(dst, last_dstaxes, bc), index_chunks(last_dstaxes; n);
            scheduler = TeamScheduler()
        )
    else
        tforeach(
            ViewBroadcast(dst, last_dstaxes, bc, Val(length(dstaxes))),
            index_chunks(last_dstaxes; n);
            scheduler = TeamScheduler()
        )
    end
    return dst
end

end
