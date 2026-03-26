module GraphData

using DataFrames, DataFramesMeta
using ModelParameters, Utility, Bellman, LogitModel, UpdateParams, Welfare

"""
Stores the grid data results for generating the 3D Laffer curve.

Fields:
- `res_base`: Baseline evaluation outcomes.
- `fuel_multiplier_grid`: Vector representing the sequence of fuel tax multipliers (X-axis).
- `car_multiplier_grid`: Vector representing the sequence of car tax multipliers (Y-axis).
- `outcomes_grid`: Matrix holding the welfare outcomes across the evaluated policy grid.
"""
struct Laffer3DData
    res_base::NamedTuple 
    fuel_multiplier_grid::Vector{Float64} 
    car_multiplier_grid::Vector{Float64}  
    outcomes_grid::Matrix{Union{Welfare.WelfareOutcomes, Nothing}} 
end

# ==============================================================================
# Empirical Data Processing Functions
# ==============================================================================

"""
Generates a suite of aggregated DataFrames containing empirical distributions and probabilities.

Parameters:
- `car_trd`: The aggregated trade DataFrame.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- A NamedTuple containing dataframes for choice probabilities, scrap probabilities, distributions, and market shares.
"""
function generate_plot_dfs(car_trd::DataFrame, mp::ModelParameter, mi::ModelIndex)
    
    # Calculate empirical conditional choice probabilities grouped by state and decision
    ccp_df = @chain car_trd begin
        @groupby(:tau, :state_index, :decision_index)
        @combine(:count = sum(:count))
        @groupby(:tau, :state_index)
        @transform(:ccp = :count ./ sum(:count))
        @select(:tau, :state_index, :decision_index, :ccp)
    end

    # Calculate empirical scrap probabilities conditional on terminating ownership
    ccp_scrap_df = @chain car_trd begin
        @subset(:state_index .!= mi.nocar_index, :decision_index .!= mi.keep_index)
        dropmissing(:d_scrap) 
        @groupby(:tau, :state_index)
        @combine(:ccp_scrap = sum(:d_scrap .* :count) / sum(:count))
        @select(:tau, :state_index, :ccp_scrap)
    end

    # Calculate the post-trade holdings distribution weighted by consumer population shares
    h_tau_df = @chain car_trd begin
        @groupby(:tau, :pstrd_index)
        @combine(:count = sum(:count))
        @groupby(:tau)
        @transform(:h_share = (:count ./ sum(:count)) .* mp.share_cnsm_type[:tau])
        @select(:tau, :pstrd_index, :h_share)
    end

    # Calculate the pre-trade state distribution weighted by consumer population shares
    q_tau_df = @chain car_trd begin
        @groupby(:tau, :state_index)
        @combine(:count = sum(:count))
        @groupby(:tau)
        @transform(:q_share = (:count ./ sum(:count)) .* mp.share_cnsm_type[:tau])
        @select(:tau, :state_index, :q_share)
    end

    # Calculate the aggregate pre-trade state distribution across all consumers
    q_agg_df = @chain q_tau_df begin
        @groupby(:state_index)
        @combine(:q_agg_share = sum(:q_share))
    end

    # Compute overall market shares by aggregating post-trade holdings strictly by car type
    marketshare_df = @chain h_tau_df begin
        leftjoin(mi.pstrd_index, on = :pstrd_index) 
        @groupby(:tau, :type) 
        @combine(:market_share = sum(:h_share))
    end

    # Calculate the distribution of purchased vehicles conditional on transacting
    purchase_df = @chain car_trd begin
        @transform(:total_pop = sum(:count))
        @subset(:decision_index .!= mi.keep_index, :decision_index .!= mi.purge_index)
        @groupby(:decision_index)
        @combine(:purchase_share = sum(:count) / first(:total_pop))
        leftjoin(mi.decision_index, on = :decision_index) 
    end

    return (; ccp_df, ccp_scrap_df, h_tau_df, q_tau_df, q_agg_df, marketshare_df, purchase_df)
end

"""
Transforms the long-format market share DataFrame into a wide matrix.

Parameters:
- `marketshare_df`: The DataFrame containing grouped market shares.

Returns:
- A numeric Matrix representing market shares spanning consumer types and car models.
"""
function get_mrkshr_matrix(marketshare_df::DataFrame)

    # Pivot the DataFrame to wide format mapping consumer types to rows
    mrkshr_wide = unstack(marketshare_df, :tau, :type, :market_share)

    # Exclude metadata columns and align the outside option logically
    select!(mrkshr_wide, Not([1, 2]), 2)

    return Matrix{Float64}(mrkshr_wide)
end

"""
Transforms the purchase distribution DataFrame into a wide matrix.

Parameters:
- `purchase_df`: The DataFrame containing unconditional purchase probabilities.

Returns:
- A numeric Matrix mapping purchase probabilities across ages and car types.
"""
function get_purchase_matrix(purchase_df::DataFrame)
    
    # Pivot the long table filling missing combinations with explicit zeroes
    purch_wide = unstack(purchase_df, :age, :type, :purchase_share, fill = 0.0)
    
    # Sort the rows ascending by age structure
    sort!(purch_wide, :age)
    
    # Extract the numerical matrix dropping the identifying age column
    purch_mat = Matrix{Float64}(purch_wide[!, Not(:age)])
    
    return purch_mat
end

"""
Extracts and structures the empirical probability matrix for retaining vehicles.

Parameters:
- `ccp_df`: The DataFrame containing conditional choice probabilities.
- `q_tau_df`: The pre-trade state distribution DataFrame.
- `mi`: The ModelIndex struct.
- `mp`: The ModelParameter struct.

Returns:
- A numeric Matrix representing the probability of keeping a car spanning ages and types.
"""
function get_keep_matrix(ccp_df::DataFrame, q_tau_df::DataFrame, mi::ModelIndex, mp::ModelParameter)
   
    # Isolate decisions corresponding to keeping the current asset
    keep_df = @subset(ccp_df, :decision_index .== mi.keep_index)
    
    # Align structural probabilities with consumer population weights
    df = innerjoin(keep_df, q_tau_df, on = [:tau, :state_index])
    df = innerjoin(df, mi.state_index, on = :state_index)
    
    # Discard non-vehicle states from the continuation framework
    df = @subset(df, :type .> 0)
    
    # Calculate the weighted average keep probability across consumer demographics
    keep_agg = @chain df begin
        @groupby(:type, :age)
        @combine(:keep_prob = sum(:ccp .* :q_share) / sum(:q_share))
    end
    
    # Preallocate an output matrix populated with NaNs to mask unobserved ages later
    max_age = Int(maximum(mi.state_index.age))
    keep_mat = fill(NaN, max_age, mp.num_car_type)
    
    # Map vectors for continuous iteration block
    agg_types = keep_agg.type
    agg_ages  = keep_agg.age
    agg_probs = keep_agg.keep_prob

    # Populate the structural matrix natively mapping age dimensions
    @inbounds for i in 1:length(agg_probs)
        a = Int(agg_ages[i])
        t = Int(agg_types[i])
        
        if a > 0 && a <= max_age
            keep_mat[a, t] = agg_probs[i]
        end
    end
    
    return keep_mat
end

"""
Extracts and structures the empirical probability matrix for scrapping vehicles.

Parameters:
- `ccp_df`: The conditional choice probability DataFrame.
- `ccp_scrap_df`: The conditional scrap probability DataFrame.
- `q_tau_df`: The pre-trade state distribution DataFrame.
- `mi`: The ModelIndex struct.
- `mp`: The ModelParameter struct.

Returns:
- A numeric Matrix representing unconditional scrap probabilities.
"""
function get_scrap_matrix(ccp_df::DataFrame, ccp_scrap_df::DataFrame, q_tau_df::DataFrame, mi::ModelIndex, mp::ModelParameter)
    
    # Extract baseline probabilities for keeping the asset
    keep_df = @chain ccp_df begin
        @subset(:decision_index .== mi.keep_index)
        @select(:tau, :state_index, :ccp_keep = :ccp)
    end

    # Merge population densities with keeping and conditional scrap behaviors
    df = leftjoin(q_tau_df, keep_df, on = [:tau, :state_index])
    df = leftjoin(df, ccp_scrap_df, on = [:tau, :state_index])

    # Substitute missing observations with strict zeroes to regularize math
    df.ccp_keep = coalesce.(df.ccp_keep, 0.0)
    df.ccp_scrap = coalesce.(df.ccp_scrap, 0.0)
    
    df = innerjoin(df, mi.state_index, on = :state_index)
    df = @subset(df, :type .> 0)
    
    # Calculate the total unconditional scrap probability scaled by consumer bases
    scrap_agg = @chain df begin
        @groupby(:type, :age)
        @combine(:scrap_prob = sum(:q_share .* (1.0 .- :ccp_keep) .* :ccp_scrap) / sum(:q_share))
    end
    
    # Preallocate an output matrix populated with NaNs
    max_age = Int(maximum(mi.state_index.age))
    scrap_mat = fill(NaN, max_age, mp.num_car_type)
    
    agg_types = scrap_agg.type
    agg_ages  = scrap_agg.age
    agg_probs = scrap_agg.scrap_prob

    # Populate the probability map directly anchoring to age and type dimensions
    @inbounds for i in 1:length(agg_probs)
        a = Int(agg_ages[i])
        t = Int(agg_types[i])
        
        if a > 0 && a <= max_age
            scrap_mat[a, t] = agg_probs[i]
        end
    end
    
    return scrap_mat
end

"""
Constructs a wide matrix delineating post-trade state frequencies for all consumer types.

Parameters:
- `h_tau_df`: The post-trade holdings DataFrame.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- A numeric Matrix of post-trade densities mapping consumer types to states.
"""
function get_pstrd_matrix(h_tau_df::DataFrame, mp::ModelParameter, mi::ModelIndex)
    
    # Initialize a zero matrix structured around consumer variants and post-trade outcomes
    pstrd_mat = zeros(Float64, mp.num_cnsm_type, mi.num_pstrd)
    
    # Distribute the fractional populations sequentially
    for row in eachrow(h_tau_df)
        tau = Int(row.tau)
        idx = Int(row.pstrd_index)
        pstrd_mat[tau, idx] = row.h_share
    end
    
    return pstrd_mat
end

# ==============================================================================
# Theoretical Model Processing Functions
# ==============================================================================

"""
Calculates the theoretical equilibrium probabilities and market structures based on the model framework.

Parameters:
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- A NamedTuple encompassing theoretical probabilities, distributions, and aggregate market metrics.
"""
function cal_probs_bymod(mp::ModelParameter, mi::ModelIndex)
    
    num_tau = mp.num_cnsm_type
    ic = Bellman.InitialCondition()
    
    # Preallocate cache arrays preserving intermediary distributions
    cache_ccp            = Vector{Matrix{Float64}}(undef, num_tau)
    cache_ccp_scrap      = Vector{Vector{Float64}}(undef, num_tau)
    
    # Preallocate master accumulators for distributions
    pstrd_dstrb          = zeros(num_tau, mi.num_pstrd)
    purch_prob_deci      = zeros(mi.num_decision)
    state_dstrb          = zeros(mi.num_state)
    keep_mass            = zeros(mi.num_state)
    scrap_mass           = zeros(mi.num_state)

    # Compute baseline physical aging matrices accommodating accidents
    (; aging_mat, acc_prob) = Bellman.cal_aging_mat(mp, mi)
    acc_prob = vcat(acc_prob, .0)

    for tau in 1:num_tau
        
        # Evaluate localized utility values and expected dynamic returns
        (; u, opval_scrap, ccp_scrap) = Utility.cal_curr_util(mp.price_init, tau, mp, mi)
        ev = Bellman.cal_ev(Val(:NLsl), u, tau, ic, mp, mi)
        ic.ev_init[:, tau] .= ev

        # Generate theoretical choice distributions
        ccp = LogitModel.cal_cond_choi_prob(u, ev, mp, mi)
        (; tra_trd, tra_keep, tra_all) = Bellman.cal_tra(ccp, mi)
        (; ctp, q) = Bellman.cal_ctp(tra_all, aging_mat, mi)

        # Distribute states mapped following the completion of transactions
        q_pt = tra_all' * q
        weight = mp.share_cnsm_type[tau]
        
        # Assimilate weighted distributions into global bounds
        pstrd_dstrb[tau, mi.col_noacc] = q_pt .* weight
        purch_prob_deci .+= (ccp' * q) .* weight

        # Compute integrated absolute scrap occurrences blending accidents and voluntary purges
        total_ccp_scrap = acc_prob .+ (1.0 .- acc_prob) .* coalesce.(ccp_scrap, .0)
        
        state_dstrb .+= q .* weight
        keep_mass .+= ccp[:, mi.keep_index] .* q .* weight
        scrap_mass .+= (1.0 .- ccp[:, mi.keep_index]) .* total_ccp_scrap .* q .* weight

        # Document matrices required for subsequent analysis
        cache_ccp[tau]           = ccp
        cache_ccp_scrap[tau]     = coalesce.(ccp_scrap, .0)
    end
 
    # Compute aggregate fractions parsing post-trade totals
    market_share = LogitModel.cal_market_share(pstrd_dstrb, mp, mi)
    
    # Matrix reshaping transformations conforming to output standard plotting layouts
    purch_mat = cal_purch_matrix(purch_prob_deci, mp, mi)
    keep_prob_state = keep_mass ./ state_dstrb
    keep_mat = cal_keep_matrix(keep_prob_state, mp, mi)
    scrap_prob_state = scrap_mass ./ state_dstrb
    scrap_mat = cal_scrap_matrix(scrap_prob_state, mp, mi)
    
    return (; cache_ccp, cache_ccp_scrap, pstrd_dstrb, market_share, purch_mat, keep_mat, scrap_mat)
end

"""
Reshapes raw decision probability vectors into a matrix organized by car age and type.

Parameters:
- `purch_prob_deci`: Vector containing raw purchase probabilities.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `purch_mat`: A formatted matrix representing purchasing likelihoods.
"""
function cal_purch_matrix(purch_prob_deci::Vector{Float64}, mp::ModelParameter, mi::ModelIndex)
    
    # Setup dimensions defining the ultimate array output boundaries
    max_age = Int(maximum(mi.decision_index.age))
    purch_mat = zeros(Float64, max_age + 1, mp.num_car_type)

    # Disaggregate references to drive optimized array population loop
    deci_types = mi.decision_index.type
    deci_ages  = mi.decision_index.age

    # Directly assign indices bypassing standard bounds checks for performance
    @inbounds for i in 1:mi.num_decision
        t = deci_types[i]
    
        # Map values corresponding strictly to vehicular acquisition options
        if t > 0
            a = deci_ages[i]
            purch_mat[Int(a) + 1, Int(t)] = purch_prob_deci[i]
        end
    end
  
    return purch_mat
end

"""
Reshapes state-conditional keep probabilities into a matrix grouped by age and car type.

Parameters:
- `keep_prob_state`: Vector containing probabilities of keeping the asset from specific states.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `keep_mat`: A formatted matrix containing keep probabilities.
"""
function cal_keep_matrix(keep_prob_state::Vector{Float64}, mp::ModelParameter, mi::ModelIndex)
    
    # Initialize array utilizing NaN entries to circumvent graphing anomalies for invalid fields
    max_age = Int(maximum(mi.state_index.age))
    keep_mat = fill(NaN, max_age, mp.num_car_type)

    state_types = mi.state_index.type
    state_ages  = mi.state_index.age

    # Project raw states directly to the geometric mapping dimensions
    @inbounds for i in 1:mi.num_state
        t = Int(state_types[i])
      
        # Ignore external options falling outside logical physical parameters
        if t > 0
            a = Int(state_ages[i])
            
            if a > 0 && a <= max_age
                keep_mat[a, t] = keep_prob_state[i]
            end
        end
    end
    
    return keep_mat
end

"""
Reshapes state-conditional scrap probabilities into a matrix organized by age and car type.

Parameters:
- `scrap_prob_state`: Vector containing overall scrap probabilities per state.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `scrap_mat`: A formatted matrix characterizing scrap potentials.
"""
function cal_scrap_matrix(scrap_prob_state::Vector{Float64}, mp::ModelParameter, mi::ModelIndex)
    
    # Allocate output bounds suppressing unobserved structural zones with NaNs
    max_age = Int(maximum(mi.state_index.age))
    scrap_mat = fill(NaN, max_age, mp.num_car_type)

    state_types = mi.state_index.type
    state_ages  = mi.state_index.age

    # Distribute the likelihoods structurally conforming with vehicle age constraints
    @inbounds for i in 1:mi.num_state
        t = Int(state_types[i])
        
        # Discard attributes mapping out to no-car scenarios
        if t > 0
            a = Int(state_ages[i])
            
            if a > 0 && a <= max_age
                scrap_mat[a, t] = scrap_prob_state[i]
            end
        end
    end
    
    return scrap_mat
end

"""
Assembles a unified DataFrame tracking price equilibria across multiple simulation scenarios.

Parameters:
- `res_base`: Baseline simulation outcome packet.
- `res_naive_exp`: Naive expectation simulation outcome packet.
- `res_naive_real`: Naive realization simulation outcome packet.
- `res_soph`: Sophisticated general equilibrium outcome packet.
- `mi`: The ModelIndex struct.

Returns:
- `df_plot`: A formatted DataFrame designed explicitly to facilitate visual mapping.
"""
function get_tax_simu_prices(res_base, res_naive_exp, res_naive_real, res_soph, mi::ModelIndex)
    
    # Outline textual labels distinguishing specific analytical paths
    scenarios = ["Baseline", "Naive, expected", "Naive, realized", "Sophisticated"]
    res_list = [res_base, res_naive_exp, res_naive_real, res_soph]
    
    # Setup recipient tabular structure
    df_plot = DataFrame(Scenario = String[], CarType = String[], Age = Int[], Price = Float64[])
    
    used_types = mi.decision_index[mi.usedcar_index, :type]
    used_ages = mi.decision_index[mi.usedcar_index, :age]
    
    for (idx, res) in enumerate(res_list)
        
        # Safely extract the ModelParameter associated with the current scenario
        mp = hasproperty(res, :mp_cf) ? res.mp_cf : (hasproperty(res, :mp) ? res.mp : res)
        
        # Extract valid equilibrium price trajectories depending on available structures
        if hasproperty(res, :pvec)
            p_used = res.pvec
        elseif hasproperty(res, :sol) && hasproperty(res.sol, :p)
            p_used = res.sol.p
        else
            p_used = mp.price_init
        end
        
        label_cartype = string.(mp.label_cartype)
        
        # Append new car baseline exogenous prices
        for c in 1:mp.num_car_type
            push!(df_plot, (scenarios[idx], label_cartype[c], 0, mp.price_newcar[c]))
        end
        
        # Distribute endogenous clearing solutions across subsequent depreciating ages
        for i in 1:length(mi.usedcar_index)
            c = Int(used_types[i])
            a = Int(used_ages[i])
            push!(df_plot, (scenarios[idx], label_cartype[c], a, p_used[i]))
        end
        
        # Close out valuations locking onto structural scrap returns
        for c in 1:mp.num_car_type
            abar = mp.car_agebar[c]
            push!(df_plot, (scenarios[idx], label_cartype[c], abar, mp.price_scrap[c]))
        end
    end
    
    # Guarantee chronological logic required by continuous plotting engines
    sort!(df_plot, [:Scenario, :CarType, :Age])
    
    return df_plot
end

# ==============================================================================
# 3D Laffer Curve Data Generation
# ==============================================================================

"""
Generates the comprehensive data grid mapping welfare variations over dual tax dimensions.

Parameters:
- `mp_mle`: The optimal baseline ModelParameter struct.
- `mi`: The ModelIndex struct.
- `up`: The UtilityParameter struct.
- `wp`: The WelfareParams struct.
- `ic`: The InitialCondition struct for state bounds.
- `num_points`: Integer scalar defining the grid density resolution.

Returns:
- A `Laffer3DData` object containing coordinate arrays and matrices of outcome iterations.
"""
function generate_laffer_3d_data(mp_mle::ModelParameter, mi::ModelIndex, up::UtilityParameter, 
                                 wp::WelfareParams, ic::Bellman.InitialCondition;
                                 num_points::Int=22)
    
    println("\n[GraphData] === Computing Baseline Equilibrium for Laffer Curve ===")
    res_base = Welfare.cal_welfare(deepcopy(mp_mle), mi, up, wp, ic)
   
    # Establish discrete continuous ranges mimicking the primary analytical intervals
    fuel_multiplier_grid = range(0.0, 3.0, length=num_points)
    car_multiplier_grid  = range(0.0, 1.5, length=num_points)
    
    # Allocate a matrix to capture the entire combinatorial iteration space
    outcomes_grid = Matrix{Union{Welfare.WelfareOutcomes, Nothing}}(nothing, num_points, num_points)
    
    num_threads = Threads.nthreads()
    println("[GraphData] === Initiating 3D Grid Scan ($(num_points)x$(num_points)) ===")
    println("[GraphData] === Using $num_threads parallel threads! ===")
    
    start_time = time()
    
    # Utilize multi-threading traversing the grid dimension to generate equilibria simultaneously
    Threads.@threads for ix in 1:num_points
        fuel_multiplier = fuel_multiplier_grid[ix]
        
        for iy in 1:num_points
            car_multiplier = car_multiplier_grid[iy]
            
            # Formulate uncoupled model environments strictly avoiding parallel parameter race conditions
            mp_current = deepcopy(mp_mle)
            
            # Map proportional scalars defining structural tax combinations
            new_tax_low = mp_current.tax_caracq_low * car_multiplier
            new_tax_high = mp_current.tax_caracq_high * car_multiplier
            
            UpdateParams.apply_car_tax_policy!(mp_current; 
                                               tax_caracq_low = new_tax_low, 
                                               tax_caracq_high = new_tax_high)
                                               
            new_fuel_tax = mp_current.tax_fuel * fuel_multiplier
            UpdateParams.apply_fuel_tax_policy!(mp_current, up; tax_fuel = new_fuel_tax)
            
            # Execute full value evaluations incorporating complete dynamic re-clearing logic
            res = Welfare.cal_welfare(mp_current, mi, up, wp, ic)
            
            # Restrict storage to terminal structures mitigating dense matrix RAM explosions
            outcomes_grid[ix, iy] = res.outcomes
        end
    end
    
    elapsed_time = time() - start_time
    println("[GraphData] === 3D Grid Scan COMPLETE in $(round(elapsed_time, digits=2)) seconds ===")
    
    return Laffer3DData(res_base, Vector(fuel_multiplier_grid), Vector(car_multiplier_grid), outcomes_grid)
end

end