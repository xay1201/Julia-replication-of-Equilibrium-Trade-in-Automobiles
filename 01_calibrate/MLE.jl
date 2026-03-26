module MLE

using DataFrames, ComponentArrays, Optim, ForwardDiff, Printf, LinearAlgebra, SciMLBase, LineSearches
using ModelParameters, MarketClear, Bellman, Utility, LogitModel, Derivative

"""
Executes a multi-stage optimization routine using trust-region algorithms to find structural parameters.

Parameters:
- `mp`: The ModelParameter struct containing base configurations.
- `mi`: The ModelIndex struct.
- `car_trd`: The DataFrame containing observed trade data.
- `algorithms`: Array of symbols indicating the sequential algorithms to use.
- `max_iters`: Array of integers dictating the maximum iterations per algorithm stage.

Returns:
- A NamedTuple containing the optimized ModelParameter struct, optimal parameter vector, asymptotic variance matrix, standard errors, t-statistics, general equilibrium solution, history of vectors, and optimization result.
"""
function solve_strct_mp(mp::ModelParameter, mi::ModelIndex, car_trd::DataFrame;
                        algorithms = [:bhhh, :bhhh, :bhhh], 
                        max_iters  = [30, 20, 10])

    # Initialize conditions and extract the initial parameter vector
    ic = Bellman.InitialCondition()
    pvec_current = gen_pvec_init(mp, mi) 
  
    pvec_history = [copy(pvec_current)]
    total_N = sum(car_trd.count)

    # Allocate separate cache arrays for the gradient to bypass redundant evaluations
    cache_pvec_g = fill(NaN, mi.num_mp) 
    cache_g      = zeros(Float64, mi.num_mp)
    
    # Allocate separate cache arrays for the Hessian to bypass redundant evaluations
    cache_pvec_H = fill(NaN, mi.num_mp)
    cache_H      = zeros(Float64, mi.num_mp, mi.num_mp)

    # Define the objective function calculating the negative log-likelihood
    f = pvec -> cal_nlogl(pvec, ic, mp, mi, car_trd)
    
    # Define the in-place gradient evaluation function
    j! = (J, pvec) -> begin
        if pvec != cache_pvec_g
            sol, score_vec = cal_market_score(pvec, ic, mp, mi, car_trd)
            if SciMLBase.successful_retcode(sol.retcode)
                cache_g .= -score_vec ./ total_N
            else
                cache_g .= 0.0
            end
            cache_pvec_g .= pvec
        end
        J .= cache_g
    end
    
    # Define the in-place Hessian evaluation function, computing gradient as a byproduct
    h! = (H, pvec) -> begin
        if pvec != cache_pvec_H
            sol, score_vec, H_mat = cal_market_hessian(pvec, ic, mp, mi, car_trd)
            if SciMLBase.successful_retcode(sol.retcode)
                cache_H .= H_mat ./ total_N
                cache_g .= -score_vec ./ total_N
                cache_pvec_g .= pvec 
            else
                cache_H .= Matrix{Float64}(I, mi.num_mp, mi.num_mp)
            end
            cache_pvec_H .= pvec
        end
        H .= cache_H
    end

    # Construct differentiable objects utilized by the Optim package
    td = TwiceDifferentiable(f, j!, h!, pvec_current)  
    od = OnceDifferentiable(f, j!, pvec_current)       

    res = nothing

    println(" Starting Multi-Stage Optimization Sequence...")
    
    # Execute the sequential optimization stages
    for i in 1:length(algorithms)
        algo_name = algorithms[i]
        iters = max_iters[i]
        
        println("\n=======================================================")
        println(" Stage $i: Running $(uppercase(string(algo_name))) for max $iters iterations")
        println("=======================================================")
        
        # Configure tolerances and solver options for the current iteration sequence
        opts = Optim.Options(
            iterations = iters,
            show_trace = true, 
            show_every = 1,
            g_tol = 1e-6, 
            f_reltol = 1e-6, 
            x_abstol = 1e-6, 
            callback = x -> (flush(stdout); return false)
        )
        
        # Dispatch the appropriate optimization algorithm
        if algo_name == :bhhh
            res = optimize(td, pvec_current, NewtonTrustRegion(), opts)
        elseif algo_name == :bfgs || algo_name == :lbfgs
            res = optimize(od, pvec_current, LBFGS(linesearch = BackTracking()), opts)
        elseif algo_name == :nelder_mead
            res = optimize(f, pvec_current, NelderMead(), opts)
        else
            error("Unknown algorithm specified: $algo_name")
        end
        
        # Archive the intermediate minimizer vector
        pvec_current = Optim.minimizer(res)
        push!(pvec_history, copy(pvec_current))
        
        # Break the loop early if the convergence target is completely satisfied
        if Optim.converged(res)
            println("\n CONVERGENCE ACHIEVED at Stage $i !")
            break
        end
    end
 
    println("\n Optimization Sequence Completed. Calculating Asymptotic Variance...")
    
    # Synchronize the final optimal vector with the main parameter struct
    mp_mle = ModelParameters.update_mp(mp, pvec_current)
    
    # Evaluate the equilibrium system at the optimum to capture terminal Hessian metrics
    sol_mle, final_score_vec, final_H_mat = cal_market_hessian(pvec_current, ic, mp_mle, mi, car_trd)
    
    # Scale and invert the final Hessian to derive asymptotic variance
    H_nlogl = final_H_mat ./ total_N
    H_nlogl .+= 1e-6 .* I(mi.num_mp)
    
    Avar_mle = inv(H_nlogl) ./ total_N
    se = sqrt.(diag(Avar_mle))
    t_stat = pvec_current ./ se
    
    return (; mp_mle, pvec_mle=pvec_current, Avar_mle, se, t_stat, sol_mle, pvec_history, res)
end

"""
Constructs a ComponentArray to flatten structural parameters into a contiguous 1D array for optimization.

Parameters:
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `pvec`: A labeled ComponentArray containing initial parameter guesses.
"""
function gen_pvec_init(mp::ModelParameter, mi::ModelIndex)
    
    # Construct a flat numerical array retaining label indexing capabilities
    pvec = ComponentArray(
        u0 = 3.5 .* ones(mp.num_cnsm_type, mp.num_car_type),
        u_age = -0.15 .* ones(mp.num_cnsm_type, mp.num_car_type),
        u_even = -ones(mp.num_cnsm_type, mp.num_car_type),

        trdcst_sell = .0,
        trdcst_sell_evt = .0,

        trdcst_psy = 5 .* ones(mp.num_cnsm_type),
        trdcst_psynocar = zeros(mp.num_cnsm_type),

        μ = 0.1 .* ones(mp.num_cnsm_type),
        sigma_s = 0.5,

        acc_0 = -5 .* ones(mp.num_car_type),
        acc_age = zeros(mp.num_car_type),
    ) 

    # Save the vector length explicitly in the index tracking struct
    mi.num_mp = length(pvec)
    return pvec
end

"""
Evaluates the negative log-likelihood of the observed data given a specific parameter vector.

Parameters:
- `pvec`: The ComponentArray of parameters.
- `ic`: The InitialCondition struct.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.
- `car_trd`: The DataFrame of observed car trades.

Returns:
- `nlogl`: The calculated negative log-likelihood scalar.
"""
function cal_nlogl(pvec::ComponentArray, ic::InitialCondition, mp::ModelParameter, mi::ModelIndex, car_trd::DataFrame)
    
    # Update state values and attempt to clear the equilibrium market
    mp = ModelParameters.update_mp(mp, pvec)
    sol = MarketClear.solve_price(ic, mp, mi)

    # Impose a severe penalty score if the equilibrium solver aborts
    if !SciMLBase.successful_retcode(sol.retcode)
        return 1e6
    end
    
    # Constrain the variance scale bounds to prevent collapse
    if pvec.sigma_s < 0.38
        return 1e6
    end

    # Cache the computed prices for subsequent iterations
    mp.price_init = sol.u

    # Formulate choice probabilities based on the stabilized equilibrium
    (; acc_prob) = Bellman.cal_aging_mat(mp, mi)
    gen_Π!(acc_prob, mp.price_init, car_trd, mp, mi)

    # Accumulate log-likelihood values scaled by observational frequency
    car_trd.logl .= log.(car_trd.Π) .* car_trd.count
    nlogl = -sum(car_trd.logl) / sum(car_trd.count)
    return nlogl
end

"""
Evaluates the analytical gradient vector of the negative log-likelihood function.

Parameters:
- `pvec`: The ComponentArray of parameters.
- `ic`: The InitialCondition struct.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.
- `car_trd`: The DataFrame of observed car trades.

Returns:
- `dnlogl`: The gradient vector of the negative log-likelihood.
"""
function cal_dnlogl(pvec::ComponentArray, ic::InitialCondition, mp::ModelParameter, mi::ModelIndex, car_trd::DataFrame)
    
    # Extract the score vector while deliberately excluding the Hessian routine
    sol, score_vec = cal_market_score(pvec, ic, mp, mi, car_trd)
    
    # Return zero gradients universally if equilibrium iterations stall
    if !SciMLBase.successful_retcode(sol.retcode)
        return zeros(Float64, mi.num_mp)
    end
    
    # Scale output uniformly mapping the population count
    total_count = sum(car_trd.count)
    dnlogl = -score_vec ./ total_count
    return dnlogl
end

"""
Evaluates the analytical BHHH Hessian matrix of the negative log-likelihood function.

Parameters:
- `pvec`: The ComponentArray of parameters.
- `ic`: The InitialCondition struct.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.
- `car_trd`: The DataFrame of observed car trades.

Returns:
- `H_nlogl`: The analytical Hessian matrix of the negative log-likelihood.
"""
function cal_hnlogl(pvec::ComponentArray, ic::InitialCondition, mp::ModelParameter, mi::ModelIndex, car_trd::DataFrame)
    
    # Execute full derivation sequence inclusive of the Hessian calculation
    sol, score_vec, H_mat = cal_market_hessian(pvec, ic, mp, mi, car_trd)
    
    # Fallback returning an identity mapping matrix upon solution failure
    if !SciMLBase.successful_retcode(sol.retcode)
        return Matrix{Float64}(I, mi.num_mp, mi.num_mp)
    end
    
    # Finalize matrix scaling factors relative to total observations
    total_count = sum(car_trd.count)
    H_nlogl = H_mat ./ total_count
    return H_nlogl
end

"""
Solves market equilibrium and computes the score vector and Hessian matrix simultaneously.

Parameters:
- `pvec`: The ComponentArray of parameters.
- `ic`: The InitialCondition struct.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.
- `car_trd`: The DataFrame of observed car trades.

Returns:
- A tuple containing the equilibrium solution, the accumulated score vector, and the accumulated Hessian matrix.
"""
function cal_market_hessian(pvec::ComponentArray, ic::InitialCondition, mp::ModelParameter, mi::ModelIndex, car_trd::DataFrame)
    
    # Synchronize variables and compute the equilibrium market state
    mp = ModelParameters.update_mp(mp, pvec)
    sol = MarketClear.solve_price(ic, mp, mi)
    
    if !SciMLBase.successful_retcode(sol.retcode)
        return sol, zeros(Float64, mi.num_mp), zeros(Float64, mi.num_mp, mi.num_mp)
    end
    
    mp.price_init = sol.u
    (; aging_mat, aging_mat_trd, acc_prob) = Bellman.cal_aging_mat(mp, mi)
    
    # Evaluate model predictions against real-world observations
    gen_Π!(acc_prob, mp.price_init, car_trd, mp, mi)
    
    # Initialize derivative reservoirs mapping market equilibrium constraints
    market_∂ed∂mp = zeros(Float64, mi.num_endoprice, mi.num_mp)
    market_∂ed∂p  = zeros(Float64, mi.num_endoprice, mi.num_endoprice)
    
    # Preallocate extensive internal caching structures ensuring performance stability
    num_tau = mp.num_cnsm_type
    cache_ccp            = Vector{Matrix{Float64}}(undef, num_tau)
    cache_ccp_scrap      = Vector{Vector{Float64}}(undef, num_tau)
    cache_dccp_dp        = Vector{Array{Float64, 3}}(undef, num_tau)
    cache_dccp_dmp       = Vector{Array{Float64, 3}}(undef, num_tau)
    cache_dccpscrap_dp   = Vector{Matrix{Float64}}(undef, num_tau)
    cache_dccpscrap_dmp  = Vector{Matrix{Float64}}(undef, num_tau)
    cache_daccp_dmp      = Vector{Matrix{Float64}}(undef, num_tau)
    
    # Iteratively map choices and Jacobian differentials for every consumer segment
    for tau in 1:num_tau
        (; u, opval_scrap, ccp_scrap) = Utility.cal_curr_util(mp.price_init, tau, mp, mi)
        ev = Bellman.cal_ev(Val(:NLsl), u, tau, ic, mp, mi)
        ic.ev_init[:, tau] .= ev

        ccp = LogitModel.cal_cond_choi_prob(u, ev, mp, mi)
        (; tra_trd, tra_keep, tra_all) = Bellman.cal_tra(ccp, mi)
        (; ctp, q) = Bellman.cal_ctp(tra_all, aging_mat, mi)

        p_mp = Derivative.cal_all_∂mp(pvec, tau, ccp, ccp_scrap, ctp, aging_mat, aging_mat_trd, tra_all, ic, mp, mi)
        p_p  = Derivative.cal_all_∂p(ccp, ccp_scrap, ctp, aging_mat, aging_mat_trd, tau, mp, mi)
        
        # Aggregate the calculated metrics into population-weighted structures
        weight = mp.share_cnsm_type[tau]
        market_∂ed∂mp .+= weight .* p_mp.∂ed∂mp
        market_∂ed∂p  .+= weight .* p_p.∂ed∂p
        
        # Commit the consumer-level arrays to the overarching cache vectors
        cache_ccp[tau]           = ccp
        cache_ccp_scrap[tau]     = coalesce.(ccp_scrap, .0)
        cache_dccp_dp[tau]       = p_p.∂ccp∂p
        cache_dccp_dmp[tau]      = p_mp.∂ccp∂mp
        cache_dccpscrap_dp[tau]  = coalesce.(p_p.∂ccpscrap∂p, .0)
        cache_dccpscrap_dmp[tau] = p_mp.∂ccpscrap∂mp
        cache_daccp_dmp[tau]     = p_mp.∂accp∂mp
    end
  
    # Initialize output variables for final summation operations
    score_vec = zeros(Float64, mi.num_mp)
    H_mat     = zeros(Float64, mi.num_mp, mi.num_mp)
    
    for tau in 1:num_tau
        # Retrieve overall differentials via implicit function theorem mapping
        (; dp_dmp, dccp_dmp, dccpscrap_dmp, daccp_dmp) = 
            Derivative.cal_total_deriv(market_∂ed∂p, market_∂ed∂mp, 
                                       cache_dccp_dp[tau], cache_dccp_dmp[tau], 
                                       cache_dccpscrap_dp[tau], cache_dccpscrap_dmp[tau], 
                                       cache_daccp_dmp[tau])
        
        # Isolate observations pertaining specifically to the active cohort
        cartrd_tau = subset(car_trd, :tau => (x -> x .== tau), view=true)
        
        # Compute analytical scoring representations relative to empirical datasets
        score_tau, H_tau = cal_score_hessian_tau(cartrd_tau, cache_ccp[tau], dccp_dmp, cache_ccp_scrap[tau], dccpscrap_dmp, acc_prob, daccp_dmp, mi)
       
        # Tally results
        score_vec .+= score_tau
        H_mat     .+= H_tau
    end
    
    return sol, score_vec, H_mat
end

"""
Solves market equilibrium and computes only the score vector, omitting Hessian calculation.

Parameters:
- `pvec`: The ComponentArray of parameters.
- `ic`: The InitialCondition struct.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.
- `car_trd`: The DataFrame of observed car trades.

Returns:
- A tuple containing the equilibrium solution and the accumulated score vector.
"""
function cal_market_score(pvec::ComponentArray, ic::InitialCondition, mp::ModelParameter, mi::ModelIndex, car_trd::DataFrame)
    
    mp = ModelParameters.update_mp(mp, pvec)
    sol = MarketClear.solve_price(ic, mp, mi)
    
    if !SciMLBase.successful_retcode(sol.retcode)
        return sol, zeros(Float64, mi.num_mp)
    end
    
    mp.price_init = sol.u
    (; aging_mat, aging_mat_trd, acc_prob) = Bellman.cal_aging_mat(mp, mi)
    
    gen_Π!(acc_prob, mp.price_init, car_trd, mp, mi)
    
    market_∂ed∂mp = zeros(Float64, mi.num_endoprice, mi.num_mp)
    market_∂ed∂p  = zeros(Float64, mi.num_endoprice, mi.num_endoprice)
    
    num_tau = mp.num_cnsm_type
    cache_ccp            = Vector{Matrix{Float64}}(undef, num_tau)
    cache_ccp_scrap      = Vector{Vector{Float64}}(undef, num_tau)
    cache_dccp_dp        = Vector{Array{Float64, 3}}(undef, num_tau)
    cache_dccp_dmp       = Vector{Array{Float64, 3}}(undef, num_tau)
    cache_dccpscrap_dp   = Vector{Matrix{Float64}}(undef, num_tau)
    cache_dccpscrap_dmp  = Vector{Matrix{Float64}}(undef, num_tau)
    cache_daccp_dmp      = Vector{Matrix{Float64}}(undef, num_tau)
    
    for tau in 1:num_tau
        (; u, opval_scrap, ccp_scrap) = Utility.cal_curr_util(mp.price_init, tau, mp, mi)
        ev = Bellman.cal_ev(Val(:NLsl), u, tau, ic, mp, mi)
        ic.ev_init[:, tau] .= ev

        ccp = LogitModel.cal_cond_choi_prob(u, ev, mp, mi)
        (; tra_trd, tra_keep, tra_all) = Bellman.cal_tra(ccp, mi)
        (; ctp, q) = Bellman.cal_ctp(tra_all, aging_mat, mi)

        p_mp = Derivative.cal_all_∂mp(pvec, tau, ccp, ccp_scrap, ctp, aging_mat, aging_mat_trd, tra_all, ic, mp, mi)
        p_p  = Derivative.cal_all_∂p(ccp, ccp_scrap, ctp, aging_mat, aging_mat_trd, tau, mp, mi)
        
        weight = mp.share_cnsm_type[tau]
        market_∂ed∂mp .+= weight .* p_mp.∂ed∂mp
        market_∂ed∂p  .+= weight .* p_p.∂ed∂p
        
        cache_ccp[tau]           = ccp
        cache_ccp_scrap[tau]     = coalesce.(ccp_scrap, .0)
        cache_dccp_dp[tau]       = p_p.∂ccp∂p
        cache_dccp_dmp[tau]      = p_mp.∂ccp∂mp
        cache_dccpscrap_dp[tau]  = coalesce.(p_p.∂ccpscrap∂p, .0)
        cache_dccpscrap_dmp[tau] = p_mp.∂ccpscrap∂mp
        cache_daccp_dmp[tau]     = p_mp.∂accp∂mp
    end
  
    score_vec = zeros(Float64, mi.num_mp)
    
    for tau in 1:num_tau
        (; dp_dmp, dccp_dmp, dccpscrap_dmp, daccp_dmp) = 
            Derivative.cal_total_deriv(market_∂ed∂p, market_∂ed∂mp, 
                                       cache_dccp_dp[tau], cache_dccp_dmp[tau], 
                                       cache_dccpscrap_dp[tau], cache_dccpscrap_dmp[tau], 
                                       cache_daccp_dmp[tau])
        
        cartrd_tau = subset(car_trd, :tau => (x -> x .== tau), view=true)
        
        # Tally the score vector exclusive of the Hessian computation sequence
        score_tau = cal_score_tau(cartrd_tau, cache_ccp[tau], dccp_dmp, cache_ccp_scrap[tau], dccpscrap_dmp, acc_prob, daccp_dmp, mi)
       
        score_vec .+= score_tau
    end
    
    return sol, score_vec
end

"""
Generates unconditional probabilities of observed state-decision pairs.

Parameters:
- `acc_prob`: Vector of accident probabilities.
- `price_eq`: Vector of equilibrium prices.
- `car_trd`: DataFrame of observed trade records updated in place.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `nothing` (Updates the `car_trd` DataFrame in-place).
"""
function gen_Π!(acc_prob::AbstractVector, price_eq::AbstractVector, car_trd::DataFrame, mp::ModelParameter, mi::ModelIndex)
    
    ccp_tau = Vector{Matrix{Float64}}(undef, mp.num_cnsm_type)
    ccp_scrap_tau = Vector{Vector{Float64}}(undef, mp.num_cnsm_type)
    
    # Store initial conditional probabilities universally
    for i in 1:mp.num_cnsm_type
        (; ccp, ccp_scrap) = MarketClear.cal_eq_Π(price_eq, i, mp, mi)
        ccp_tau[i] = ccp
        ccp_scrap_tau[i] = coalesce.(ccp_scrap, 0.0) 
    end

    N_obs = nrow(car_trd)
    Pi_out = zeros(Float64, N_obs)

    # Cast reference columns natively prioritizing fast iteration protocols
    is_vec       = Vector{Int}(car_trd.state_index)::Vector{Int}
    id_vec       = Vector{Int}(car_trd.decision_index)::Vector{Int}
    tau_vec      = Vector{Int}(car_trd.tau)::Vector{Int}
    scrap_vec    = Vector{Int}(coalesce.(car_trd.d_scrap, -1))::Vector{Int}
    car_type_vec = Vector{Int}(car_trd.s_car_type)::Vector{Int}

    @inbounds for i in 1:N_obs
        tau = tau_vec[i]
        is = is_vec[i]
        id = id_vec[i]
        scrap_val = scrap_vec[i]
        s_car_type = car_type_vec[i]
   
        Pcar = ccp_tau[tau][is, id]

        # Calculate logical constraints combining probabilities
        if is == mi.nocar_index
            Pi_out[i] = Pcar
        elseif id == mi.keep_index
            Pa = acc_prob[is]
            Pi_out[i] = Pcar * (1.0 - Pa)
        elseif scrap_val == 1
            Ps = ccp_scrap_tau[tau][is]
            Pa = acc_prob[is]
            is_clunker = mi.cluk_index[s_car_type]
            Pclunker = ccp_tau[tau][is_clunker, id]
            # Probabilities incorporating distinct accident replacement logic
            Pi_out[i] = Pcar * Ps * (1.0 - Pa) + Pclunker * Pa
        else
            Ps = ccp_scrap_tau[tau][is]
            Pa = acc_prob[is]
            # Normal trading path discarding scrap and accident events
            Pi_out[i] = Pcar * (1.0 - Ps) * (1.0 - Pa)
        end
    end
    
    # Restrict theoretical zeroes guarding against instability
    car_trd.Π = max.(Pi_out, 1e-10)
end

"""
Calculates the score vector and Hessian matrix for a specific consumer type.

Parameters:
- `cartrd_tau`: Subset DataFrame for the specific consumer type.
- `ccp`: Conditional choice probability matrix.
- `dccp_dmp`: Total derivative array of CCP with respect to model parameters.
- `ccp_scrap`: Scrap conditional choice probability vector.
- `dccpscrap_dmp`: Total derivative matrix of scrap CCP with respect to model parameters.
- `acc_prob`: Vector of accident probabilities.
- `daccp_dmp`: Matrix of accident probability derivatives.
- `mi`: The ModelIndex struct.

Returns:
- `score_vec`: The accumulated score vector for this consumer type.
- `H_mat`: The accumulated Hessian matrix for this consumer type.
"""
function cal_score_hessian_tau(cartrd_tau::AbstractDataFrame, ccp::AbstractMatrix, dccp_dmp::AbstractArray,
                       ccp_scrap::AbstractVector, dccpscrap_dmp::AbstractMatrix,
                       acc_prob::AbstractVector, daccp_dmp::AbstractMatrix, mi::ModelIndex)
    
    num_mp = size(dccp_dmp, 3)
    N_obs  = nrow(cartrd_tau)
    
    # Cast variables enforcing structural type stability
    ccp_scrap_clean = Vector{Float64}(coalesce.(ccp_scrap, 0.0))::Vector{Float64}
    acc_prob_vec    = Vector{Float64}(acc_prob)::Vector{Float64}
    ccp_mat         = Matrix{Float64}(ccp)::Matrix{Float64}

    # Retrieve columns representing individual observations mapping dimensions
    is_vec       = Vector{Int}(cartrd_tau.state_index)::Vector{Int}
    id_vec       = Vector{Int}(cartrd_tau.decision_index)::Vector{Int}
    scrap_vec    = Vector{Int}(coalesce.(cartrd_tau.d_scrap, -1))::Vector{Int}
    car_type_vec = Vector{Int}(cartrd_tau.s_car_type)::Vector{Int}
    count_vec    = Vector{Float64}(cartrd_tau.count)::Vector{Float64}
    Pi_vec       = Vector{Float64}(cartrd_tau.Π)::Vector{Float64}
    
    # Permute array limits positioning parametric differentials structurally
    dccp_dmp_perm      = Array{Float64, 3}(permutedims(dccp_dmp, (3, 1, 2)))::Array{Float64, 3}   
    dccpscrap_dmp_perm = Matrix{Float64}(permutedims(coalesce.(dccpscrap_dmp, .0), (2, 1)))::Matrix{Float64}
    daccp_dmp_perm     = Matrix{Float64}(permutedims(daccp_dmp, (2, 1)))::Matrix{Float64} 

    score_vec = zeros(Float64, num_mp)
    H_mat     = zeros(Float64, num_mp, num_mp)
    dPi       = zeros(Float64, num_mp)

    @inbounds for i in 1:N_obs
        is         = is_vec[i]
        id         = id_vec[i]
        scrap_val  = scrap_vec[i]
        s_car_type = car_type_vec[i]
        count      = count_vec[i]
        Pi         = max(Pi_vec[i], 1e-10)
        
        Pcar = ccp_mat[is, id]
        
        # Define chain rule branches calculating differential combinations
        if is == mi.nocar_index
            for ip in 1:num_mp
                dPi[ip] = dccp_dmp_perm[ip, is, id]
            end
            
        elseif id == mi.keep_index
            Pa = acc_prob_vec[is]
            for ip in 1:num_mp
                dPcar = dccp_dmp_perm[ip, is, id]
                dPa   = daccp_dmp_perm[ip, is]
                dPi[ip] = dPcar * (1.0 - Pa) - Pcar * dPa
            end
            
        elseif scrap_val == 1   
            Ps = ccp_scrap_clean[is]  
            Pa = acc_prob_vec[is]
            is_clunker = mi.cluk_index[s_car_type]
            Pclunker = ccp_mat[is_clunker, id]
            
            for ip in 1:num_mp
                dPcar     = dccp_dmp_perm[ip, is, id]
                dPs       = dccpscrap_dmp_perm[ip, is]
                dPa       = daccp_dmp_perm[ip, is]
                dPclunker = dccp_dmp_perm[ip, is_clunker, id]
             
                dPi[ip] = dPcar * Ps * (1.0 - Pa) + 
                          Pcar * dPs * (1.0 - Pa) - 
                          Pcar * Ps * dPa + 
                          dPclunker * Pa + 
                          Pclunker * dPa
            end
            
        else
            Ps = ccp_scrap_clean[is] 
            Pa = acc_prob_vec[is]
          
            for ip in 1:num_mp
                dPcar = dccp_dmp_perm[ip, is, id]
                dPs   = dccpscrap_dmp_perm[ip, is]
                dPa   = daccp_dmp_perm[ip, is]
  
                dPi[ip] = dPcar * (1.0 - Ps) * (1.0 - Pa) - 
                          Pcar * dPs * (1.0 - Pa) - 
                          Pcar * (1.0 - Ps) * dPa
            end
        end
        
        # Scale likelihood derivatives by underlying observations
        inv_Pi      = 1.0 / Pi
        weight_grad = count * inv_Pi
        weight_Hess = count * inv_Pi * inv_Pi

        # Accumulate linear gradient matrix results
        for ip in 1:num_mp
            score_vec[ip] += weight_grad * dPi[ip]
        end

        # Map and assign upper triangular Hessian structural data
        for jp in 1:num_mp
            H_weight = weight_Hess * dPi[jp]
            for ip in 1:jp
                H_mat[ip, jp] += H_weight * dPi[ip]
            end
        end
    end

    # Complete the Hessian matrix applying mirrored symmetry
    for jp in 1:(num_mp - 1)
        for ip in (jp + 1):num_mp
            H_mat[ip, jp] = H_mat[jp, ip]
        end
    end

    return score_vec, H_mat
end

"""
Calculates the score vector for a specific consumer type.

Parameters:
- `cartrd_tau`: Subset DataFrame for the specific consumer type.
- `ccp`: Conditional choice probability matrix.
- `dccp_dmp`: Total derivative array of CCP with respect to model parameters.
- `ccp_scrap`: Scrap conditional choice probability vector.
- `dccpscrap_dmp`: Total derivative matrix of scrap CCP with respect to model parameters.
- `acc_prob`: Vector of accident probabilities.
- `daccp_dmp`: Matrix of accident probability derivatives.
- `mi`: The ModelIndex struct.

Returns:
- `score_vec`: The accumulated score vector for this consumer type.
"""
function cal_score_tau(cartrd_tau::AbstractDataFrame, ccp::AbstractMatrix, dccp_dmp::AbstractArray,
                       ccp_scrap::AbstractVector, dccpscrap_dmp::AbstractMatrix,
                       acc_prob::AbstractVector, daccp_dmp::AbstractMatrix, mi::ModelIndex)
    
    num_mp = size(dccp_dmp, 3)
    N_obs  = nrow(cartrd_tau)
    
    # Cast variables enforcing structural type stability
    ccp_scrap_clean = Vector{Float64}(coalesce.(ccp_scrap, 0.0))::Vector{Float64}
    acc_prob_vec    = Vector{Float64}(acc_prob)::Vector{Float64}
    ccp_mat         = Matrix{Float64}(ccp)::Matrix{Float64}

    # Retrieve columns representing individual observations mapping dimensions
    is_vec       = Vector{Int}(cartrd_tau.state_index)::Vector{Int}
    id_vec       = Vector{Int}(cartrd_tau.decision_index)::Vector{Int}
    scrap_vec    = Vector{Int}(coalesce.(cartrd_tau.d_scrap, -1))::Vector{Int}
    car_type_vec = Vector{Int}(cartrd_tau.s_car_type)::Vector{Int}
    count_vec    = Vector{Float64}(cartrd_tau.count)::Vector{Float64}
    Pi_vec       = Vector{Float64}(cartrd_tau.Π)::Vector{Float64}
    
    # Permute array limits positioning parametric differentials structurally
    dccp_dmp_perm      = Array{Float64, 3}(permutedims(dccp_dmp, (3, 1, 2)))::Array{Float64, 3}   
    dccpscrap_dmp_perm = Matrix{Float64}(permutedims(coalesce.(dccpscrap_dmp, .0), (2, 1)))::Matrix{Float64}
    daccp_dmp_perm     = Matrix{Float64}(permutedims(daccp_dmp, (2, 1)))::Matrix{Float64} 

    score_vec = zeros(Float64, num_mp)
    dPi       = zeros(Float64, num_mp)

    @inbounds for i in 1:N_obs
        is         = is_vec[i]
        id         = id_vec[i]
        scrap_val  = scrap_vec[i]
        s_car_type = car_type_vec[i]
        count      = count_vec[i]
    
        Pi         = max(Pi_vec[i], 1e-10)
        
        Pcar = ccp_mat[is, id]
        
        # Define chain rule branches calculating differential combinations
        if is == mi.nocar_index
            for ip in 1:num_mp
                dPi[ip] = dccp_dmp_perm[ip, is, id]
            end
            
        elseif id == mi.keep_index
            Pa = acc_prob_vec[is]
            for ip in 1:num_mp
                dPcar = dccp_dmp_perm[ip, is, id]
                dPa   = daccp_dmp_perm[ip, is]
                dPi[ip] = dPcar * (1.0 - Pa) - Pcar * dPa
            end
            
        elseif scrap_val == 1   
            Ps = ccp_scrap_clean[is]  
            Pa = acc_prob_vec[is]
            is_clunker = mi.cluk_index[s_car_type]
            Pclunker = ccp_mat[is_clunker, id]
            
            for ip in 1:num_mp
                dPcar     = dccp_dmp_perm[ip, is, id]
                dPs       = dccpscrap_dmp_perm[ip, is]
                dPa       = daccp_dmp_perm[ip, is]
                dPclunker = dccp_dmp_perm[ip, is_clunker, id]
             
                dPi[ip] = dPcar * Ps * (1.0 - Pa) + 
                          Pcar * dPs * (1.0 - Pa) - 
                          Pcar * Ps * dPa + 
                          dPclunker * Pa + 
                          Pclunker * dPa
            end
            
        else
            Ps = ccp_scrap_clean[is] 
            Pa = acc_prob_vec[is]
          
            for ip in 1:num_mp
                dPcar = dccp_dmp_perm[ip, is, id]
                dPs   = dccpscrap_dmp_perm[ip, is]
                dPa   = daccp_dmp_perm[ip, is]
  
                dPi[ip] = dPcar * (1.0 - Ps) * (1.0 - Pa) - 
                          Pcar * dPs * (1.0 - Pa) - 
                          Pcar * (1.0 - Ps) * dPa
            end
        end
        
        # Scale likelihood derivatives by underlying observations
        inv_Pi      = 1.0 / Pi
        weight_grad = count * inv_Pi

        # Accumulate linear gradient matrix results
        for ip in 1:num_mp
            score_vec[ip] += weight_grad * dPi[ip]
        end
    end

    return score_vec
end

end