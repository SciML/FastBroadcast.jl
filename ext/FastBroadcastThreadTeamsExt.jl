module FastBroadcastThreadTeamsExt

using FastBroadcast: FastBroadcast, Serial, fast_materialize, fast_materialize!, _view,
    _can_partition, _check_fast_materialize, _fast_materialize_block!, use_fast_broadcast
using ArrayInterface: indices_do_not_alias
using Base.Broadcast: AbstractArrayStyle, Broadcasted
using ThreadTeams: ThreadTeams, TeamScheduler, tforeach, index_chunks

# The last axis of `dst` is split into one contiguous chunk per thread (fewer when the
# axis is short, one when called from inside another ThreadTeams loop or with a single
# thread). The chunks run on ThreadTeams' persistent worker team with the `TeamScheduler`:
# chunk 1 on the calling task, the others on the sticky worker tasks.
#
# On FastBroadcast's fast path, a chunk is materialized by the serial
# kernel over the block's indices into the original arrays (`_fast_materialize_block!`).
# Other broadcast styles are materialized by `Base` on views of the chunk.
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
    if use_fast_broadcast(S) && !(S <: AbstractArrayStyle{0})
        return FastBroadcast.fast_materialize_threaded!(
            similar(bc, Base.Broadcast.combine_eltypes(bc.f, bc.args)),
            bc
        )
    end
    return fast_materialize(Serial(), bc)
end

function FastBroadcast.fast_materialize_threaded!(dst, bc::Broadcasted{S}) where {S}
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
    n = ThreadTeams.nchunks(last_dstaxes, TeamScheduler())
    if fast
        tforeach(
            BlockBroadcast(dst, last_dstaxes, bc), index_chunks(last_dstaxes; n);
            scheduler = TeamScheduler()
        )
    else
        tforeach(
            ViewBroadcast(dst, last_dstaxes, bc, ndims),
            index_chunks(last_dstaxes; n);
            scheduler = TeamScheduler()
        )
    end
    return dst
end

end
