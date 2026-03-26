module LogitModel

using DataFrames, SparseArrays, LinearAlgebra
using ModelParameters, Bellman, Tools

export pkg_probs, balance_df

"""
Computes and packages all core probability matrices and distributions derived from trade data or theory.

Parameters:
- `car_trd`: The aggregated trade DataFrame.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- A NamedTuple containing conditional choice probabilities, conditional scrap probabilities, post-trade distributions, state distributions, and aggregated market shares.
"""
function pkg_probs(car_trd::DataFrame, mp::ModelParameter, mi::ModelIndex)
    ccp = cal_cond_choi_prob(car_trd, mp, mi)
    ccp_scrap = cal_cond_choi_prob_scrap(car_trd, mp, mi)
    pstrd_dstrb = cal_pstrd_dstrb(car_trd, mp, mi)
    state_dstrb = cal_state_dstrb(car_trd, mp, mi)
    market_share = cal_market_share(pstrd_dstrb, mp, mi)
    return(; ccp, ccp_scrap, pstrd_dstrb, state_dstrb, market_share)
end

"""
Calculates the empirical conditional choice probabilities directly from observable trade data.

Parameters:
- `car_trd`: The observed trade data DataFrame.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `ccp`: A three-dimensional array housing empirical choice probabilities.
"""
function cal_cond_choi_prob(car_trd::DataFrame, mp::ModelParameter, mi::ModelIndex)
    
    # Group observations across consumer type, state, and specific decision
    count_tau = combine(groupby(car_trd, [:tau, :state_index, :decision_index]),
                :count => sum => :count)

    # Calculate local probability shares normalized by the state grouping
    transform!(groupby(count_tau, [:tau, :state_index]), :count => (x -> x ./ sum(x)) => :share)

    # Balance the structural dimensions and merge empirical results
    (; nt, ns, nd, df) = balance_df(Val(:tau), Val(:state), Val(:deci), mp, mi)
    df = leftjoin(df, count_tau, on=[:tau, :state_index, :decision_index])
    sort!(df, [:decision_index, :state_index, :tau])

    # Reshape choice data into a standardized array structure
    ccp = reshape(df.share, nt, ns, nd)

    return ccp
end

"""
Calculates the theoretical conditional choice probabilities using logit specifications and value functions.

Parameters:
- `util`: The baseline choice-specific utility matrix.
- `ev`: The expected continuation value vector.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `ccp`: A matrix representing the modeled conditional choice probabilities.
"""
function cal_cond_choi_prob(util::AbstractMatrix, ev::AbstractVector,
                            mp::ModelParameter, mi::ModelIndex)

    # Extract dynamic choice-specific values
    (; v) = Bellman.cal_deci_val(util, ev, mp, mi)

    # Compute expected value limits using stable logsum algebra
    ev_new = logsum.(eachrow(coalesce.(v, -Inf)))

    # Compute exponential probabilities scaled by the logit variance factor
    ccp = exp.((coalesce.(v, -Inf) .- ev_new) ./ mp.sigma)

    return ccp
end

"""
Calculates empirical scrap probabilities strictly conditional on an active trade decision.

Parameters:
- `car_trd`: The observed trade data DataFrame.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `ccp_scrap`: A matrix housing the empirical probabilities representing scrapping behavior.
"""
function cal_cond_choi_prob_scrap(car_trd::DataFrame, mp::ModelParameter, mi::ModelIndex)

    # Isolate relevant observations featuring an owned vehicle and a non-keep action
    nokeep = subset(car_trd, :state => (x -> x.!= "nocar"), 
                             :decision => (y -> y.!="keep"))

    # Tabulate cumulative trade instances specific to valid consumer states
    total_count = combine(groupby(nokeep, [:tau, :state_index]), :count => sum => :count)

    # Tabulate the subset of trades that culminated directly in scrapping
    scrap_count = subset(nokeep, :d_scrap => (x -> x .== 1), skipmissing=true) |>
                  (x -> combine(groupby(x, [:tau, :state_index]), :count => sum => :scrap))
    
    # Calculate raw shares mapping to scrapping
    on = [:tau, :state_index]
    scrap_share = innerjoin(total_count, scrap_count, on=on)
    scrap_share.scrap_share = scrap_share.scrap ./ scrap_share.count

    # Balance dimensions for the matrix reshape block
    (; nt, ns, df) = balance_df(Val(:tau), Val(:state), mp, mi)
    df = leftjoin(df, scrap_share, on=on)
    sort!(df, [:state_index, :tau])

    # Convert the normalized data into a probability matrix
    ccp_scrap = reshape(df.scrap_share, nt, ns)
    return ccp_scrap
end

"""
Calculates theoretical probabilities of scrapping evaluating residual selling values against raw scrap returns.

Parameters:
- `prices_sell`: Vector characterizing the market selling limits for the vehicle state space.
- `prices_scrap`: Vector representing terminal baseline returns for vehicle disposal.
- `cnsm_type`: Scalar identifying the targeted consumer cohort profile.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- A NamedTuple encompassing the optional baseline values and derived logit scrap probabilities.
"""
function cal_cond_choi_prob_scrap(prices_sell::AbstractVector, prices_scrap::AbstractVector,
                                  cnsm_type::Int, mp::ModelParameter, mi::ModelIndex)

    # Preallocate target outcome arrays across the state space index
    opval_scrap = Vector{Union{eltype(prices_sell), Missing}}(undef, mi.num_state)
    ccp_scrap = Vector{Union{eltype(prices_sell), Missing}}(undef, mi.num_state)
    
    # Calculate pure arbitrage vector mapping difference in residual disposal valuations
    p = vcat(prices_scrap' .- prices_sell', zeros(length(prices_scrap))')

    # Apply the logsum protocol evaluating structural options for active states
    opval_scrap[mi.excluk_index] = mp.endo_scrap .* logsum.(eachcol(mp.μ[cnsm_type] .* p), mp.sigma_s)[mi.excluk_index]
    ccp_scrap[mi.excluk_index] = 1.0 .- exp.(-opval_scrap ./ mp.sigma_s)[mi.excluk_index]

    # Constrain bounds for predefined clunker state thresholds
    opval_scrap[mi.cluk_index] .= .0
    opval_scrap[mi.nocar_index] = missing

    # Set hard constraints restricting valid choices within bounding states
    ccp_scrap[mi.cluk_index] .= 1.0
    ccp_scrap[mi.nocar_index] = missing

    return (; opval_scrap, ccp_scrap)
end

"""
Calculates the post-trade empirical distribution of holdings isolated across specific consumer types.

Parameters:
- `car_trd`: The observed trade data DataFrame.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `pstrd_dstrb`: Matrix storing normalized final state shares multiplied by cohort demographics.
"""
function cal_pstrd_dstrb(car_trd::DataFrame, mp::ModelParameter, mi::ModelIndex)

    # Accumulate the count densities mapped specifically against the final transaction post-indices
    pstrd_dstrb = combine(groupby(car_trd, [:tau, :pstrd_index]), :count => sum => :count)

    # Normalize within demographic clusters
    transform!(groupby(pstrd_dstrb, :tau), :count => (x -> x ./ sum(x)) => :share)

    # Format bounds mapping against model state limits
    (; nt, npt, df) = balance_df(Val(:tau), Val(:pstrd), mp, mi)
    on = [:tau, :pstrd_index]
    df = leftjoin(df, pstrd_dstrb, on=on)
    sort!(df, [:pstrd_index, :tau])

    # Convert the vector data into an applicable target distribution matrix
    pstrd_dstrb = reshape(df.share, nt, npt) .* mp.share_cnsm_type
    return pstrd_dstrb
end

"""
Calculates the empirical pre-trade distribution matrix delineating the opening position of fleets.

Parameters:
- `car_trd`: The observed trade data DataFrame.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `state_dstrb`: Pre-trade distribution matrix spanning the state spectrum scaled by population weighting.
"""
function cal_state_dstrb(car_trd::DataFrame, mp::ModelParameter, mi::ModelIndex)

    # Extract initial counts grouped strictly by starting states
    state_dstrb = combine(groupby(car_trd, [:tau, :state_index]), :count => sum => :count)

    # Compute structural density metrics strictly bounded by cohort classifications
    transform!(groupby(state_dstrb, :tau), :count => (x -> x ./ sum(x)) => :share)

    # Standardize data structure layout corresponding with core model frameworks
    (; nt, ns, df) = balance_df(Val(:tau), Val(:state), mp, mi)
    on = [:tau, :state_index]
    df = leftjoin(df, state_dstrb, on=on)
    sort!(df, [:state_index, :tau])

    # Transform outputs into dense matrix specifications
    state_dstrb = reshape(df.share, nt, ns) .* mp.share_cnsm_type
    return state_dstrb    
end

"""
Computes the overall market share breakdown translating individual decisions into macro benchmarks.

Parameters:
- `pstrd_dstrb`: The structural post-trade density matrix characterizing finalized ownership metrics.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `market_share`: Consolidated market fraction mapped directly to distinct structural car types.
"""
function cal_market_share(pstrd_dstrb::AbstractMatrix, mp::ModelParameter, mi::ModelIndex)
    
    # Establish a sparse bridging matrix to collapse specific ages into unified car types
    row_index = 1:mi.num_pstrd
    col_index = [fill(i, mp.car_agebar[i]) for i in 1:length(mp.car_agebar)]
    col_index = vcat(col_index..., [length(mp.car_agebar)+1])
    S = sparse(row_index, col_index, 1)

    # Derive macro metrics via sparse array multiplications
    market_share = coalesce.(pstrd_dstrb, 0.0) * S
    return market_share
end

"""
Generates a complete Cartesian product DataFrame establishing strict indexing baselines across tau and state.

Parameters:
- `::Val{:tau}`: Value type enforcing dispatch routing.
- `::Val{:state}`: Value type enforcing dispatch routing.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- A NamedTuple encompassing scaling boundary values and the merged cross-joined DataFrame template.
"""
function balance_df(::Val{:tau}, ::Val{:state}, mp::ModelParameter, mi::ModelIndex)

    # Establish discrete target scopes
    nt = mp.num_cnsm_type
    df_t = DataFrame(:tau => 1:nt)
    ns = mi.num_state
    df_s = DataFrame(:state_index => 1:ns)

    # Map the exhaustive combinatorial permutations
    df = crossjoin(df_t, df_s)

    return (; nt, ns, df)
end

"""
Generates a comprehensive Cartesian product DataFrame establishing continuous mapping baselines inclusive of decisions.

Parameters:
- `::Val{:tau}`: Value type enforcing dispatch routing.
- `::Val{:state}`: Value type enforcing dispatch routing.
- `::Val{:deci}`: Value type enforcing dispatch routing.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- A NamedTuple encompassing matrix scaling values and the resulting baseline DataFrame schema.
"""
function balance_df(::Val{:tau}, ::Val{:state}, ::Val{:deci}, 
                    mp::ModelParameter, mi::ModelIndex)

    # Compile array vectors for consumer segments
    nt = mp.num_cnsm_type
    df_t = DataFrame(:tau => 1:nt)

    # Compile array vectors depicting possible states
    ns = mi.num_state
    df_s = DataFrame(:state_index => 1:ns)

    # Compile array vectors denoting action pathways
    nd = mi.num_decision
    df_d = DataFrame(:decision_index => 1:nd)

    # Link indices using complete combinations
    df = crossjoin(df_t, df_s, df_d)

    return (; nt, ns, nd, df)
end

"""
Generates a structured Cartesian mapping focusing specifically on valid post-trade combinations.

Parameters:
- `::Val{:tau}`: Value type enforcing dispatch routing.
- `::Val{:pstrd}`: Value type enforcing dispatch routing.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- A NamedTuple specifying bounding dimension parameters alongside the constructed baseline schema.
"""
function balance_df(::Val{:tau}, ::Val{:pstrd}, mp::ModelParameter, mi::ModelIndex)

    # Formulate demographic identifiers
    nt = mp.num_cnsm_type
    df_t = DataFrame(:tau => 1:nt)

    # Formulate target condition identifiers
    npt = mi.num_pstrd
    df_pt = DataFrame(:pstrd_index => 1:npt)

    # Merge frameworks systematically
    df = crossjoin(df_t, df_pt)

    return (; nt, npt, df)
end

end