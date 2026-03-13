module LogitModel

using DataFrames, SparseArrays, LinearAlgebra
using ModelParameters, Bellman, Tools

export pkg_probs, balance_df



function pkg_probs(car_trd::DataFrame, mp::ModelParameter, mi::ModelIndex)
    ccp = cal_cond_choi_prob(car_trd, mp, mi)
    ccp_scrap = cal_cond_choi_prob_scrap(car_trd, mp, mi)
    pstrd_dstrb = cal_pstrd_dstrb(car_trd, mp, mi)
    state_dstrb = cal_state_dstrb(car_trd, mp, mi)
    market_share = cal_market_share(pstrd_dstrb, mp, mi)
    return(; ccp, ccp_scrap, pstrd_dstrb, state_dstrb, market_share)
end


function cal_cond_choi_prob(car_trd::DataFrame, mp::ModelParameter, mi::ModelIndex)
    
    # combine sum of :count groupby [:tau, :state_index, :decision_index]
    count_tau = combine(groupby(car_trd, [:tau, :state_index, :decision_index]),
                :count => sum => :count)

    # standardize within each group of [:tau, :state_index]
    transform!(groupby(count_tau, [:tau, :state_index]), :count => (x -> x ./ sum(x)) => :share)

    # balance and merge
    (; nt, ns, nd, df) = balance_df(Val(:tau), Val(:state), Val(:deci),
                                    mp, mi)
    df = leftjoin(df, count_tau, on=[:tau, :state_index, :decision_index])
    sort!(df, [:decision_index, :state_index, :tau])

    # reshape conditional choice probability array
    # dimension: tau - state - decision
    ccp = reshape(df.share, nt, ns, nd)

    return ccp
end


function cal_cond_choi_prob(util::AbstractMatrix, ev::AbstractVector,
                            mp::ModelParameter, mi::ModelIndex)

    # decision value
    (; v) = Bellman.cal_deci_val(util, ev, mp, mi)

    # expected value of each state
    ev_new = logsum.(eachrow(coalesce.(v, -Inf)))

    # conditional choice probability
    ccp = exp.((coalesce.(v, -Inf) .- ev_new) ./ mp.sigma)

    return ccp
end


function cal_cond_choi_prob_scrap(car_trd::DataFrame, mp::ModelParameter, mi::ModelIndex)

    # no keep requires owning car for state and no keep for decisioin
    nokeep = subset(car_trd, :state => (x -> x.!= "nocar"), 
                             :decision => (y -> y.!="keep"))

    # total count for particular consumer type and state 
    total_count = combine(groupby(nokeep, [:tau, :state_index]), :count => sum => :count)

    # scrap count fro particular consumer type and state
    scrap_count = subset(nokeep, :d_scrap => (x -> x .== 1), skipmissing=true) |>
                  (x -> combine(groupby(x, [:tau, :state_index]), :count => sum => :scrap))
    
    # scrap share
    on = [:tau, :state_index]
    scrap_share = innerjoin(total_count, scrap_count, on=on)
    scrap_share.scrap_share = scrap_share.scrap ./ scrap_share.count

    # balance and merge
    (; nt, ns, df) = balance_df(Val(:tau), Val(:state), mp, mi)
    df = leftjoin(df, scrap_share, on=on)
    sort!(df, [:state_index, :tau])

    # conditional choice scrap probability
    ccp_scrap = reshape(df.scrap_share, nt, ns)
    return ccp_scrap
end


function cal_cond_choi_prob_scrap(prices_sell::AbstractVector, prices_scrap::AbstractVector,
                                  cnsm_type::Int, mp::ModelParameter, mi::ModelIndex)
    #=
        Calculate conditional choice probability of scrap given selling price and scrap price based
    on the assumption of GEV...
        Input : 
    =#

    # 
    opval_scrap = Vector{Union{eltype(prices_sell), Missing}}(undef, mi.num_state)
    ccp_scrap = Vector{Union{eltype(prices_sell), Missing}}(undef, mi.num_state)
    
    #
    p = vcat(prices_scrap' .- prices_sell', zeros(length(prices_scrap))')

    # expected value of purge containing scrap and sell decision
    # aggregate by logsum function for each type of consumer
    opval_scrap[mi.excluk_index] = mp.endo_scrap .* logsum.(eachcol(mp.μ[cnsm_type] .* p), mp.sigma_s)[mi.excluk_index]
    ccp_scrap[mi.excluk_index] = 1.0 .- exp.(-opval_scrap ./ mp.sigma_s)[mi.excluk_index]

    # optional value of scrap 
    opval_scrap[mi.cluk_index] .= .0
    opval_scrap[mi.nocar_index] = missing

    # conditional choice probability of scrap rather than sell
    ccp_scrap[mi.cluk_index] .= 1.0
    ccp_scrap[mi.nocar_index] = missing

    return (; opval_scrap, ccp_scrap)
end


function cal_pstrd_dstrb(car_trd::DataFrame, mp::ModelParameter, mi::ModelIndex)

    # combine sum of :count groupby [:tau, :pstrd_index]
    pstrd_dstrb = combine(groupby(car_trd, [:tau, :pstrd_index]), :count => sum => :count)

    # standardize within each group of [:tau]
    transform!(groupby(pstrd_dstrb, :tau), :count => (x -> x ./ sum(x)) => :share)

    # balance and merge
    (; nt, npt, df) = balance_df(Val(:tau), Val(:pstrd), mp, mi)
    on = [:tau, :pstrd_index]
    df = leftjoin(df, pstrd_dstrb, on=on)
    sort!(df, [:pstrd_index, :tau])

    # post trade distribution matrix
    # dimension: tau - pstrd_index
    pstrd_dstrb = reshape(df.share, nt, npt) .* mp.share_cnsm_type
    return pstrd_dstrb
end


function cal_state_dstrb(car_trd::DataFrame, mp::ModelParameter, mi::ModelIndex)

    # combine sum of :count groupby [:tau, :state_index]
    state_dstrb = combine(groupby(car_trd, [:tau, :state_index]), :count => sum => :count)

    # standardize withon each group of [:tau]
    transform!(groupby(state_dstrb, :tau), :count => (x -> x ./ sum(x)) => :share)

    # balance and merge
    (; nt, ns, df) = balance_df(Val(:tau), Val(:state), mp, mi)
    on = [:tau, :state_index]
    df = leftjoin(df, state_dstrb, on=on)
    sort!(df, [:state_index, :tau])

    # state distribution matrix
    # dimension: tau - state_index
    state_dstrb = reshape(df.share, nt, ns) .* mp.share_cnsm_type
    return state_dstrb    

end


function cal_market_share(pstrd_dstrb::AbstractMatrix, mp::ModelParameter, mi::ModelIndex)
    
    # generate sparse matrix 
    row_index = 1:mi.num_pstrd
    col_index = [fill(i, mp.car_agebar[i]) for i in 1:length(mp.car_agebar)]
    col_index = vcat(col_index..., [length(mp.car_agebar)+1])
    S = sparse(row_index, col_index, 1)

    # A × B
    market_share = coalesce.(pstrd_dstrb, 0.0) * S
    return market_share
end


function balance_df(::Val{:tau}, ::Val{:state}, mp::ModelParameter, mi::ModelIndex)

    # product of tau and state index
    nt = mp.num_cnsm_type
    df_t = DataFrame(:tau => 1:nt)
    ns = mi.num_state
    df_s = DataFrame(:state_index => 1:ns)

    df = crossjoin(df_t, df_s)

    return (; nt, ns, df)
end


function balance_df(::Val{:tau}, ::Val{:state}, ::Val{:deci}, 
                    mp::ModelParameter, mi::ModelIndex)

    # product of tau, state_index and decision_index
    nt = mp.num_cnsm_type
    df_t = DataFrame(:tau => 1:nt)

    ns = mi.num_state
    df_s = DataFrame(:state_index => 1:ns)

    nd = mi.num_decision
    df_d = DataFrame(:decision_index => 1:nd)

    df = crossjoin(df_t, df_s, df_d)

    return (; nt, ns, nd, df)

end


function balance_df(::Val{:tau}, ::Val{:pstrd}, mp::ModelParameter, mi::ModelIndex)

    # 
    nt = mp.num_cnsm_type
    df_t = DataFrame(:tau => 1:nt)

    npt = mi.num_pstrd
    df_pt = DataFrame(:pstrd_index => 1:npt)

    df = crossjoin(df_t, df_pt)

    return (; nt, npt, df)
end


end