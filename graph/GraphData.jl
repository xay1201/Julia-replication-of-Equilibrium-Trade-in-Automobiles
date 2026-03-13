module  GraphData

using DataFrames, DataFramesMeta
using ModelParameters, Utility, Bellman, LogitModel

# =
# By Data
# =

function generate_plot_dfs(car_trd::DataFrame, mp::ModelParameter, mi::ModelIndex)
    
    # Calculate conditional choice probabilities
    ccp_df = @chain car_trd begin
        @groupby(:tau, :state_index, :decision_index)
        @combine(:count = sum(:count))
        @groupby(:tau, :state_index)
        @transform(:ccp = :count ./ sum(:count))
        @select(:tau, :state_index, :decision_index, :ccp)
    end

    # Calculate scrap probabilities conditional on trading
    ccp_scrap_df = @chain car_trd begin
        @subset(:state_index .!= mi.nocar_index, :decision_index .!= mi.keep_index)
        dropmissing(:d_scrap) # Ensure missing values from keep/no car are strictly dropped
        @groupby(:tau, :state_index)
        @combine(:ccp_scrap = sum(:d_scrap .* :count) / sum(:count))
        @select(:tau, :state_index, :ccp_scrap)
    end

    # Calculate post-trade holdings distribution weighted by consumer type population shares
    h_tau_df = @chain car_trd begin
        @groupby(:tau, :pstrd_index)
        @combine(:count = sum(:count))
        @groupby(:tau)
        @transform(:h_share = (:count ./ sum(:count)) .* mp.share_cnsm_type[:tau])
        @select(:tau, :pstrd_index, :h_share)
    end

    # Calculate pre-trade state distribution weighted by consumer type population shares
    q_tau_df = @chain car_trd begin
        @groupby(:tau, :state_index)
        @combine(:count = sum(:count))
        @groupby(:tau)
        @transform(:q_share = (:count ./ sum(:count)) .* mp.share_cnsm_type[:tau])
        @select(:tau, :state_index, :q_share)
    end

    # Calculate aggregate pre-trade state distribution
    q_agg_df = @chain q_tau_df begin
        @groupby(:state_index)
        @combine(:q_agg_share = sum(:q_share))
    end

    # Compute market shares by aggregating post-trade holdings by car type
    marketshare_df = @chain h_tau_df begin
        leftjoin(mi.pstrd_index, on = :pstrd_index) 
        @groupby(:tau, :type) 
        @combine(:market_share = sum(:h_share))
    end

    # Calculate distribution of purchased cars (unconditional probability)
    purchase_df = @chain car_trd begin
        @transform(:total_pop = sum(:count))
        # Filter out "Keep" and "Purge" (choosing outside option) to only keep actual purchases
        @subset(:decision_index .!= mi.keep_index, :decision_index .!= mi.purge_index)
        @groupby(:decision_index)
        @combine(:purchase_share = sum(:count) / first(:total_pop))
        # Join with decision index to get the exact car type and age purchased
        leftjoin(mi.decision_index, on = :decision_index) 
    end

    # Return tidy dataframes as a named tuple
    return (; ccp_df, ccp_scrap_df, h_tau_df, q_tau_df, q_agg_df, marketshare_df, purchase_df)
end


function get_mrkshr_matrix(marketshare_df::DataFrame)

    # unstack 
    mrkshr_wide = unstack(marketshare_df, :tau, :type, :market_share)

    # drop the :tau column and put nocar at the end
    select!(mrkshr_wide, Not([1, 2]), 2)

    return Matrix{Float64}(mrkshr_wide)
end


function get_purchase_matrix(purchase_df::DataFrame)
    # 1. Pivot the long table to wide format
    # Rows will be :age, Columns will be :type, Values will be :purchase_share
    # Any missing combination (no purchases for that age/type) is filled with 0.0
    purch_wide = unstack(purchase_df, :age, :type, :purchase_share, fill = 0.0)
    
    # 2. Sort by age to ensure the rows are strictly ascending (e.g., 0, 1, 2, 3...)
    sort!(purch_wide, :age)
    
    # 3. Extract the numeric values into a standard Julia Matrix
    # We drop the :age column so it only contains the probability data
    purch_mat = Matrix{Float64}(purch_wide[!, Not(:age)])
    
    return purch_mat
end


function get_keep_matrix(ccp_df::DataFrame, q_tau_df::DataFrame, mi::ModelIndex, mp::ModelParameter)
    
    # 1. Extract keep decisions
    keep_df = @subset(ccp_df, :decision_index .== mi.keep_index)
    
    # 2. Join with pre-trade distribution to get consumer weights
    df = innerjoin(keep_df, q_tau_df, on = [:tau, :state_index])
    
    # 3. Join with state index to identify car type and age
    df = innerjoin(df, mi.state_index, on = :state_index)
    
    # 4. Filter for actual cars (ignore "no car" state)
    df = @subset(df, :type .> 0)
    
    # 5. Calculate weighted average keep probability across consumer types
    keep_agg = @chain df begin
        @groupby(:type, :age)
        @combine(:keep_prob = sum(:ccp .* :q_share) / sum(:q_share))
    end
    
    # 6. Preallocate output matrix (Rows: Age 1 to max_age, Cols: CarType)
    # Using NaN allows the plotting function to safely ignore invalid/unobserved ages
    max_age = Int(maximum(mi.state_index.age))
    keep_mat = fill(NaN, max_age, mp.num_car_type)
    
    # 7. Extract raw columns into vectors for blazing-fast iteration
    agg_types = keep_agg.type
    agg_ages  = keep_agg.age
    agg_probs = keep_agg.keep_prob

    # 8. Populate matrix using a highly optimized index loop
    @inbounds for i in 1:length(agg_probs)
        a = Int(agg_ages[i])
        t = Int(agg_types[i])
        
        # Map to matrix: Age `a` goes to row `a`
        # Note: Age 0 cars cannot be kept, so `a` starts from 1 safely.
        if a > 0 && a <= max_age
            keep_mat[a, t] = agg_probs[i]
        end
    end
    
    return keep_mat
end


function get_scrap_matrix(ccp_df::DataFrame, ccp_scrap_df::DataFrame, q_tau_df::DataFrame, mi::ModelIndex, mp::ModelParameter)
    
    # Extract keep probabilities for each consumer type and state
    keep_df = @chain ccp_df begin
        @subset(:decision_index .== mi.keep_index)
        @select(:tau, :state_index, :ccp_keep = :ccp)
    end

    # Join pre-trade distribution with keep probabilities
    df = leftjoin(q_tau_df, keep_df, on = [:tau, :state_index])
    
    # Join with conditional scrap probabilities
    df = leftjoin(df, ccp_scrap_df, on = [:tau, :state_index])

    # Replace missing probabilities with 0.0 for states with no specific decisions observed
    df.ccp_keep = coalesce.(df.ccp_keep, 0.0)
    df.ccp_scrap = coalesce.(df.ccp_scrap, 0.0)
    
    # Join with state index to identify car type and age
    df = innerjoin(df, mi.state_index, on = :state_index)
    
    # Filter for actual cars (ignore "no car" state)
    df = @subset(df, :type .> 0)
    
    # Calculate weighted average unconditional scrap probability across consumer types
    scrap_agg = @chain df begin
        @groupby(:type, :age)
        @combine(:scrap_prob = sum(:q_share .* (1.0 .- :ccp_keep) .* :ccp_scrap) / sum(:q_share))
    end
    
    # Preallocate output matrix (Rows: Age 1 to max_age, Cols: CarType)
    max_age = Int(maximum(mi.state_index.age))
    scrap_mat = fill(NaN, max_age, mp.num_car_type)
    
    # Extract raw columns into vectors for fast iteration
    agg_types = scrap_agg.type
    agg_ages  = scrap_agg.age
    agg_probs = scrap_agg.scrap_prob

    # Populate matrix using an optimized index loop
    @inbounds for i in 1:length(agg_probs)
        a = Int(agg_ages[i])
        t = Int(agg_types[i])
        
        # Map to matrix: Age `a` goes to row `a`
        if a > 0 && a <= max_age
            scrap_mat[a, t] = agg_probs[i]
        end
    end
    
    return scrap_mat
end


# =
# By Model
# =
function cal_probs_bymod(mp::ModelParameter, mi::ModelIndex)
    
    num_tau = mp.num_cnsm_type
    ic = Bellman.InitialCondition()
    
    # Preallocate arrays for intermediate variables
    cache_ccp            = Vector{Matrix{Float64}}(undef, num_tau)
    cache_ccp_scrap      = Vector{Vector{Float64}}(undef, num_tau)
    
    # Preallocate accumulators for distributions and probabilities
    pstrd_dstrb          = zeros(num_tau, mi.num_pstrd)
    purch_prob_deci      = zeros(mi.num_decision)
    state_dstrb          = zeros(mi.num_state)
    # state_dstrb_tau      = zeros(mp.num_cnsm_type, mi.num_state)
    keep_mass            = zeros(mi.num_state)
    scrap_mass           = zeros(mi.num_state)

    # Compute the physical aging matrix 
    (; aging_mat, acc_prob) = Bellman.cal_aging_mat(mp, mi)
    acc_prob = vcat(acc_prob, .0)

    for tau in 1:num_tau
        (; u, opval_scrap, ccp_scrap) = Utility.cal_curr_util(mp.price_init, tau, mp, mi)
        ev = Bellman.cal_ev(Val(:NLsl), u, tau, ic, mp, mi)
        ic.ev_init[:, tau] .= ev

        ccp = LogitModel.cal_cond_choi_prob(u, ev, mp, mi)
        (; tra_trd, tra_keep, tra_all) = Bellman.cal_tra(ccp, mi)
        (; ctp, q) = Bellman.cal_ctp(tra_all, aging_mat, mi)

        # Compute the post-trade state distribution
        q_pt = tra_all' * q
        
        # Extract the population weight for the current consumer type
        weight = mp.share_cnsm_type[tau]
        
        # Store the weighted post-trade distribution
        pstrd_dstrb[tau, :] = q_pt .* weight

        # Accumulate unconditional purchase probabilities
        purch_prob_deci .+= (ccp' * q) .* weight

        # Calculate Total Scrap Probability (Accident + Voluntary)
        total_ccp_scrap = acc_prob .+ (1.0 .- acc_prob) .* coalesce.(ccp_scrap, .0)
        
        # Accumulate the absolute mass of vehicle holdings and kept vehicles
        # state_dstrb_tau[tau, :] .= q
        state_dstrb .+= q .* weight
        keep_mass .+= ccp[:, mi.keep_index] .* q .* weight

        # Use the combined `total_ccp_scrap` to match the data exactly
        scrap_mass .+= (1.0 .- ccp[:, mi.keep_index]) .* total_ccp_scrap .* q .* weight

        # Store consumer-specific choice and scrap probabilities
        cache_ccp[tau]           = ccp
        cache_ccp_scrap[tau]     = coalesce.(ccp_scrap, .0)
    end
 
    # Calculate aggregate market shares
    market_share = LogitModel.cal_market_share(pstrd_dstrb, mp, mi)
    
    # Reshape purchase probabilities into an Age x Type matrix
    purch_mat = cal_purch_matrix(purch_prob_deci, mp, mi)
    
    # Compute the aggregate keep probability for each state
    keep_prob_state = keep_mass ./ state_dstrb
    keep_mat = cal_keep_matrix(keep_prob_state, mp, mi)

    # Compute the aggregate unconditional scrap probability for each state and reshape
    scrap_prob_state = scrap_mass ./ state_dstrb
    scrap_mat = cal_scrap_matrix(scrap_prob_state, mp, mi)
    
    return (; cache_ccp, cache_ccp_scrap, pstrd_dstrb, market_share, purch_mat, keep_mat, scrap_mat)
end


function cal_purch_matrix(purch_prob_deci::Vector{Float64}, mp::ModelParameter, mi::ModelIndex)
    
    # Preallocate the purchase matrix
    max_age = Int(maximum(mi.decision_index.age))
    purch_mat = zeros(Float64, max_age + 1, mp.num_car_type)

    # Extract raw columns from the DataFrame into vectors for blazing-fast iteration
    deci_types = mi.decision_index.type
    deci_ages  = mi.decision_index.age

    # Use @inbounds to disable bounds checking for maximum performance
    @inbounds for i in 1:mi.num_decision
        t = deci_types[i]
        
        # Filter for actual car purchase decisions (ignoring keep/purge where type <= 0)
        if t > 0
            a = deci_ages[i]
            # Map to matrix: Age 0 -> Row 1
            purch_mat[Int(a) + 1, Int(t)] = purch_prob_deci[i]
        end
    end
    
    return purch_mat
end


function cal_keep_matrix(keep_prob_state::Vector{Float64}, mp::ModelParameter, mi::ModelIndex)
    
    # Preallocate the matrix with NaN to ignore unobserved ages during plotting
    max_age = Int(maximum(mi.state_index.age))
    keep_mat = fill(NaN, max_age, mp.num_car_type)

    # Extract columns into vectors for fast iteration
    state_types = mi.state_index.type
    state_ages  = mi.state_index.age

    # Disable bounds checking for performance
    @inbounds for i in 1:mi.num_state
        t = Int(state_types[i])
        
        # Filter out the outside option 
        if t > 0
            a = Int(state_ages[i])
            
            # Map car age directly to the row index
            if a > 0 && a <= max_age
                keep_mat[a, t] = keep_prob_state[i]
            end
        end
    end
    
    return keep_mat
end


function cal_scrap_matrix(scrap_prob_state::Vector{Float64}, mp::ModelParameter, mi::ModelIndex)
    
    # Preallocate the matrix with NaN to ignore unobserved ages during plotting
    max_age = Int(maximum(mi.state_index.age))
    scrap_mat = fill(NaN, max_age, mp.num_car_type)

    # Extract columns into vectors for fast iteration
    state_types = mi.state_index.type
    state_ages  = mi.state_index.age

    # Disable bounds checking for performance
    @inbounds for i in 1:mi.num_state
        t = Int(state_types[i])
        
        # Filter out the outside option (no car)
        if t > 0
            a = Int(state_ages[i])
            
            # Map car age directly to the row index
            if a > 0 && a <= max_age
                scrap_mat[a, t] = scrap_prob_state[i]
            end
        end
    end
    
    return scrap_mat
end


end