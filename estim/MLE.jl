module MLE

using DataFrames, ComponentArrays, Optim, ForwardDiff, Printf, LinearAlgebra, SciMLBase, LineSearches
using ModelParameters, MarketClear, Bellman, Utility, LogitModel, Derivative

# Executes a multi-stage optimization routine using trust-region algorithms to find 
# structural parameters. Defines the objective and derivative functions, manages 
# parameter updates, and computes the asymptotic variance-covariance matrix.
function solve_strct_mp(mp::ModelParameter, mi::ModelIndex, car_trd::DataFrame;
                        algorithms = [:bhhh, :bhhh, :bhhh], 
                        max_iters  = [20, 20, 10])

    ic = Bellman.InitialCondition()
    pvec_current = gen_pvec_init(mp, mi) 
  
    pvec_history = [copy(pvec_current)]
    total_N = sum(car_trd.count)

    # Allocates separate cache arrays for the gradient and Hessian to avoid 
    # redundant evaluations.
    cache_pvec_g = fill(NaN, mi.num_mp) 
    cache_g      = zeros(Float64, mi.num_mp)
    
    cache_pvec_H = fill(NaN, mi.num_mp)
    cache_H      = zeros(Float64, mi.num_mp, mi.num_mp)

    # Evaluates the objective function.
    f = pvec -> cal_nlogl(pvec, ic, mp, mi, car_trd)
    
    # Defines the in-place gradient evaluation function. Bypasses the Hessian calculation.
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
    
    # Defines the in-place Hessian evaluation function. Evaluates both the gradient 
    # and the Hessian simultaneously.
    h! = (H, pvec) -> begin
        if pvec != cache_pvec_H
            sol, score_vec, H_mat = cal_market_hessian(pvec, ic, mp, mi, car_trd)
            if SciMLBase.successful_retcode(sol.retcode)
                cache_H .= H_mat ./ total_N
                
                # Updates the gradient cache as a free byproduct of the Hessian calculation.
                cache_g .= -score_vec ./ total_N
                cache_pvec_g .= pvec 
            else
                cache_H .= Matrix{Float64}(I, mi.num_mp, mi.num_mp)
            end
            cache_pvec_H .= pvec
        end
        H .= cache_H
    end

    # Constructs Optim differentiable objects.
    td = TwiceDifferentiable(f, j!, h!, pvec_current)  
    od = OnceDifferentiable(f, j!, pvec_current)       

    res = nothing

    println(" Starting Multi-Stage Optimization Sequence...")
    
    # Executes the optimization across multiple stages defined by the algorithms array.
    for i in 1:length(algorithms)
        algo_name = algorithms[i]
        iters = max_iters[i]
        
        println("\n=======================================================")
        println(" Stage $i: Running $(uppercase(string(algo_name))) for max $iters iterations")
        println("=======================================================")
        
        # Configures optimization tolerances and options for the current stage.
        opts = Optim.Options(
            iterations = iters,
            show_trace = true, 
            show_every = 1,
            g_tol = 1e-6, 
            f_reltol = 1e-6, 
            x_abstol = 1e-6, 
            callback = x -> (flush(stdout); return false)
        )
        
        # Executes the chosen optimization algorithm.
        if algo_name == :bhhh
            res = optimize(td, pvec_current, NewtonTrustRegion(), opts)
        elseif algo_name == :bfgs || algo_name == :lbfgs
            res = optimize(od, pvec_current, LBFGS(linesearch = BackTracking()), opts)
        elseif algo_name == :nelder_mead
            res = optimize(f, pvec_current, NelderMead(), opts)
        else
            error("Unknown algorithm specified: $algo_name")
        end
        
        # Updates the starting parameter vector.
        pvec_current = Optim.minimizer(res)
        push!(pvec_history, copy(pvec_current))
        
        # Terminates the loop if convergence criteria are met.
        if Optim.converged(res)
            println("\n CONVERGENCE ACHIEVED at Stage $i !")
            break
        end
    end
 
    println("\n Optimization Sequence Completed. Calculating Asymptotic Variance...")
    
    # Updates model parameters with the estimated values.
    mp_mle = ModelParameters.update_mp(mp, pvec_current)
    
    # Evaluates the model at the optimum to obtain final scores and Hessian.
    sol_mle, final_score_vec, final_H_mat = cal_market_hessian(pvec_current, ic, mp_mle, mi, car_trd)
    
    # Computes the asymptotic variance matrix.
    H_nlogl = final_H_mat ./ total_N
    
    # Adds a diagonal loading to the Hessian matrix to ensure invertibility.
    H_nlogl .+= 1e-6 .* I(mi.num_mp)
    
    Avar_mle = inv(H_nlogl) ./ total_N
    
    # Calculates standard errors and t-statistics.
    se = sqrt.(diag(Avar_mle))
    t_stat = pvec_current ./ se
    
    return (; mp_mle, pvec_mle=pvec_current, Avar_mle, se, t_stat, sol_mle, pvec_history, res)
end


# Constructs a ComponentArray to flatten the structural parameters into a 
# contiguous one-dimensional array required by the optimizer while maintaining labeled access.
function gen_pvec_init(mp::ModelParameter, mi::ModelIndex)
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

    mi.num_mp = length(pvec)
    return pvec
end


# Evaluates the negative log-likelihood of the observed data given a parameter vector.
function cal_nlogl(pvec::ComponentArray, ic::InitialCondition, mp::ModelParameter, mi::ModelIndex, car_trd::DataFrame)
    
    mp = ModelParameters.update_mp(mp, pvec)
    sol = MarketClear.solve_price(ic, mp, mi)

    # Returns a large scalar penalty if the general equilibrium fails to converge.
    if !SciMLBase.successful_retcode(sol.retcode)
        return 1e6
    end
    
    # Make sure sigma_s not too small
    if pvec.sigma_s < 0.35
        return 1e6
    end

    # Updates the initial price guess for subsequent evaluations.
    mp.price_init = sol.u

    (; acc_prob) = Bellman.cal_aging_mat(mp, mi)
    gen_Π!(acc_prob, mp.price_init, car_trd, mp, mi)

    car_trd.logl .= log.(car_trd.Π) .* car_trd.count
    nlogl = -sum(car_trd.logl) / sum(car_trd.count)
    return nlogl
end


# Evaluates the analytical gradient vector of the negative log-likelihood function.
# Disables the calculation of the Hessian matrix.
function cal_dnlogl(pvec::ComponentArray, ic::InitialCondition, mp::ModelParameter, mi::ModelIndex, car_trd::DataFrame)
    
    sol, score_vec = cal_market_score(pvec, ic, mp, mi, car_trd)
    
    if !SciMLBase.successful_retcode(sol.retcode)
        return zeros(Float64, mi.num_mp)
    end
    
    total_count = sum(car_trd.count)
    dnlogl = -score_vec ./ total_count
    return dnlogl
end


# Evaluates the analytical BHHH Hessian matrix of the negative log-likelihood function.
# Enables the calculation of the Hessian matrix.
function cal_hnlogl(pvec::ComponentArray, ic::InitialCondition, mp::ModelParameter, mi::ModelIndex, car_trd::DataFrame)
    
    sol, score_vec, H_mat = cal_market_hessian(pvec, ic, mp, mi, car_trd)
    
    if !SciMLBase.successful_retcode(sol.retcode)
        return Matrix{Float64}(I, mi.num_mp, mi.num_mp)
    end
    
    total_count = sum(car_trd.count)
    H_nlogl = H_mat ./ total_count
    return H_nlogl
end


# Solves the market equilibrium and computes the partial and total derivatives 
# of the choice probabilities. Aggregates the excess demand Jacobians and constructs the 
# gradient vector and the Hessian matrix.
function cal_market_hessian(pvec::ComponentArray, ic::InitialCondition, mp::ModelParameter, mi::ModelIndex, car_trd::DataFrame)
    
    mp = ModelParameters.update_mp(mp, pvec)
    sol = MarketClear.solve_price(ic, mp, mi)
    
    # Returns zero arrays if the solver fails to converge.
    if !SciMLBase.successful_retcode(sol.retcode)
        return sol, zeros(Float64, mi.num_mp), zeros(Float64, mi.num_mp, mi.num_mp)
    end
    
    mp.price_init = sol.u
    (; aging_mat, aging_mat_trd, acc_prob) = Bellman.cal_aging_mat(mp, mi)
    
    gen_Π!(acc_prob, mp.price_init, car_trd, mp, mi)
    
    # Preallocates arrays for the market-level excess demand partial Jacobians.
    market_∂ed∂mp = zeros(Float64, mi.num_endoprice, mi.num_mp)
    market_∂ed∂p  = zeros(Float64, mi.num_endoprice, mi.num_endoprice)
    
    # Preallocates arrays to store partial derivatives for each consumer type.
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
        
        # Aggregates the partial derivatives into market-level excess demand matrices.
        weight = mp.share_cnsm_type[tau]
        market_∂ed∂mp .+= weight .* p_mp.∂ed∂mp
        market_∂ed∂p  .+= weight .* p_p.∂ed∂p
        
        # Stores consumer-specific intermediate variables into the preallocated arrays.
        cache_ccp[tau]           = ccp
        cache_ccp_scrap[tau]     = coalesce.(ccp_scrap, .0)
        cache_dccp_dp[tau]       = p_p.∂ccp∂p
        cache_dccp_dmp[tau]      = p_mp.∂ccp∂mp
        cache_dccpscrap_dp[tau]  = coalesce.(p_p.∂ccpscrap∂p, .0)
        cache_dccpscrap_dmp[tau] = p_mp.∂ccpscrap∂mp
        cache_daccp_dmp[tau]     = p_mp.∂accp∂mp
    end
    
    # Calculates total derivatives and accumulates the score and Hessian matrix.
    score_vec = zeros(Float64, mi.num_mp)
    H_mat     = zeros(Float64, mi.num_mp, mi.num_mp)
    
    for tau in 1:num_tau
        # Extracts cached variables and computes total derivatives.
        (; dp_dmp, dccp_dmp, dccpscrap_dmp, daccp_dmp) = 
            Derivative.cal_total_deriv(market_∂ed∂p, market_∂ed∂mp, 
                                       cache_dccp_dp[tau], cache_dccp_dmp[tau], 
                                       cache_dccpscrap_dp[tau], cache_dccpscrap_dmp[tau], 
                                       cache_daccp_dmp[tau])
        
        cartrd_tau = subset(car_trd, :tau => (x -> x .== tau), view=true)
        
        score_tau, H_tau = cal_score_hessian_tau(cartrd_tau, cache_ccp[tau], dccp_dmp, cache_ccp_scrap[tau], dccpscrap_dmp, acc_prob, daccp_dmp, mi)
       
        score_vec .+= score_tau
        H_mat     .+= H_tau
    end
    
    return sol, score_vec, H_mat
end


# Solves the market equilibrium and computes the partial and total derivatives 
# of the choice probabilities. Aggregates the excess demand Jacobians and constructs 
# the gradient vector, completely omitting the Hessian matrix calculation.
function cal_market_score(pvec::ComponentArray, ic::InitialCondition, mp::ModelParameter, mi::ModelIndex, car_trd::DataFrame)
    
    mp = ModelParameters.update_mp(mp, pvec)
    sol = MarketClear.solve_price(ic, mp, mi)
    
    # Returns zero arrays if the solver fails to converge.
    if !SciMLBase.successful_retcode(sol.retcode)
        return sol, zeros(Float64, mi.num_mp)
    end
    
    mp.price_init = sol.u
    (; aging_mat, aging_mat_trd, acc_prob) = Bellman.cal_aging_mat(mp, mi)
    
    gen_Π!(acc_prob, mp.price_init, car_trd, mp, mi)
    
    # Preallocates arrays for the market-level excess demand partial Jacobians.
    market_∂ed∂mp = zeros(Float64, mi.num_endoprice, mi.num_mp)
    market_∂ed∂p  = zeros(Float64, mi.num_endoprice, mi.num_endoprice)
    
    # Preallocates arrays to store partial derivatives for each consumer type.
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
        
        # Aggregates the partial derivatives into market-level excess demand matrices.
        weight = mp.share_cnsm_type[tau]
        market_∂ed∂mp .+= weight .* p_mp.∂ed∂mp
        market_∂ed∂p  .+= weight .* p_p.∂ed∂p
        
        # Stores consumer-specific intermediate variables into the preallocated arrays.
        cache_ccp[tau]           = ccp
        cache_ccp_scrap[tau]     = coalesce.(ccp_scrap, .0)
        cache_dccp_dp[tau]       = p_p.∂ccp∂p
        cache_dccp_dmp[tau]      = p_mp.∂ccp∂mp
        cache_dccpscrap_dp[tau]  = coalesce.(p_p.∂ccpscrap∂p, .0)
        cache_dccpscrap_dmp[tau] = p_mp.∂ccpscrap∂mp
        cache_daccp_dmp[tau]     = p_mp.∂accp∂mp
    end
    
    # Calculates total derivatives and accumulates the score vector.
    score_vec = zeros(Float64, mi.num_mp)
    
    for tau in 1:num_tau
        # Extracts cached variables and computes total derivatives.
        (; dp_dmp, dccp_dmp, dccpscrap_dmp, daccp_dmp) = 
            Derivative.cal_total_deriv(market_∂ed∂p, market_∂ed∂mp, 
                                       cache_dccp_dp[tau], cache_dccp_dmp[tau], 
                                       cache_dccpscrap_dp[tau], cache_dccpscrap_dmp[tau], 
                                       cache_daccp_dmp[tau])
        
        cartrd_tau = subset(car_trd, :tau => (x -> x .== tau), view=true)
        
        score_tau = cal_score_tau(cartrd_tau, cache_ccp[tau], dccp_dmp, cache_ccp_scrap[tau], dccpscrap_dmp, acc_prob, daccp_dmp, mi)
       
        score_vec .+= score_tau
    end
    
    return sol, score_vec
end


# Generates choice probabilities. Calculates the unconditional probabilities of the 
# observed state-decision pairs using physical state transitions and conditional choice probabilities.
function gen_Π!(acc_prob::AbstractVector, price_eq::AbstractVector, car_trd::DataFrame, mp::ModelParameter, mi::ModelIndex)
    
    ccp_tau = Vector{Matrix{Float64}}(undef, mp.num_cnsm_type)
    ccp_scrap_tau = Vector{Vector{Float64}}(undef, mp.num_cnsm_type)
    
    for i in 1:mp.num_cnsm_type
        (; ccp, ccp_scrap) = MarketClear.cal_eq_Π(price_eq, i, mp, mi)
        ccp_tau[i] = ccp
        ccp_scrap_tau[i] = coalesce.(ccp_scrap, 0.0) 
    end

    N_obs = nrow(car_trd)
    Pi_out = zeros(Float64, N_obs)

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
            Pi_out[i] = Pcar * Ps * (1.0 - Pa) + Pclunker * Pa
        else
            Ps = ccp_scrap_tau[tau][is]
            Pa = acc_prob[is]
            Pi_out[i] = Pcar * (1.0 - Ps) * (1.0 - Pa)
        end
    end
    
    car_trd.Π = max.(Pi_out, 1e-10)
end


# Calculates the score vector and Hessian matrix for a specific consumer type.
function cal_score_hessian_tau(cartrd_tau::AbstractDataFrame, ccp::AbstractMatrix, dccp_dmp::AbstractArray,
                       ccp_scrap::AbstractVector, dccpscrap_dmp::AbstractMatrix,
                       acc_prob::AbstractVector, daccp_dmp::AbstractMatrix, mi::ModelIndex)
    
    num_mp = size(dccp_dmp, 3)
    N_obs  = nrow(cartrd_tau)
    
    # Converts variables to specific types to enforce type stability.
    ccp_scrap_clean = Vector{Float64}(coalesce.(ccp_scrap, 0.0))::Vector{Float64}
    acc_prob_vec    = Vector{Float64}(acc_prob)::Vector{Float64}
    ccp_mat         = Matrix{Float64}(ccp)::Matrix{Float64}

    # Extracts and converts DataFrame columns.
    is_vec       = Vector{Int}(cartrd_tau.state_index)::Vector{Int}
    id_vec       = Vector{Int}(cartrd_tau.decision_index)::Vector{Int}
    scrap_vec    = Vector{Int}(coalesce.(cartrd_tau.d_scrap, -1))::Vector{Int}
    car_type_vec = Vector{Int}(cartrd_tau.s_car_type)::Vector{Int}
    count_vec    = Vector{Float64}(cartrd_tau.count)::Vector{Float64}
    Pi_vec       = Vector{Float64}(cartrd_tau.Π)::Vector{Float64}
    
    # Permutes array dimensions to map the parameter index to the first dimension.
    dccp_dmp_perm      = Array{Float64, 3}(permutedims(dccp_dmp, (3, 1, 2)))::Array{Float64, 3}   
    dccpscrap_dmp_perm = Matrix{Float64}(permutedims(coalesce.(dccpscrap_dmp, .0), (2, 1)))::Matrix{Float64}
    daccp_dmp_perm     = Matrix{Float64}(permutedims(daccp_dmp, (2, 1)))::Matrix{Float64} 

    # Preallocates arrays for the score vector, Hessian matrix, and probability derivatives.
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
        
        # Calculates the total derivative of the choice probability.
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
        
        # Accumulates the gradient and Hessian matrix.
        # Computes weighting factors.
        inv_Pi      = 1.0 / Pi
        weight_grad = count * inv_Pi
        weight_Hess = count * inv_Pi * inv_Pi

        # Accumulates the score vector.
        for ip in 1:num_mp
            score_vec[ip] += weight_grad * dPi[ip]
        end

        # Accumulates the upper triangular portion of the Hessian matrix.
        for jp in 1:num_mp
            H_weight = weight_Hess * dPi[jp]
            for ip in 1:jp
                H_mat[ip, jp] += H_weight * dPi[ip]
            end
        end
    end

    # Fills the lower triangular part of the Hessian matrix by symmetry.
    for jp in 1:(num_mp - 1)
        for ip in (jp + 1):num_mp
            H_mat[ip, jp] = H_mat[jp, ip]
        end
    end

    return score_vec, H_mat
end


# Calculates the score vector for a specific consumer type.
function cal_score_tau(cartrd_tau::AbstractDataFrame, ccp::AbstractMatrix, dccp_dmp::AbstractArray,
                       ccp_scrap::AbstractVector, dccpscrap_dmp::AbstractMatrix,
                       acc_prob::AbstractVector, daccp_dmp::AbstractMatrix, mi::ModelIndex)
    
    num_mp = size(dccp_dmp, 3)
    N_obs  = nrow(cartrd_tau)
    
    # Converts variables to specific types to enforce type stability.
    ccp_scrap_clean = Vector{Float64}(coalesce.(ccp_scrap, 0.0))::Vector{Float64}
    acc_prob_vec    = Vector{Float64}(acc_prob)::Vector{Float64}
    ccp_mat         = Matrix{Float64}(ccp)::Matrix{Float64}

    # Extracts and converts DataFrame columns.
    is_vec       = Vector{Int}(cartrd_tau.state_index)::Vector{Int}
    id_vec       = Vector{Int}(cartrd_tau.decision_index)::Vector{Int}
    scrap_vec    = Vector{Int}(coalesce.(cartrd_tau.d_scrap, -1))::Vector{Int}
    car_type_vec = Vector{Int}(cartrd_tau.s_car_type)::Vector{Int}
    count_vec    = Vector{Float64}(cartrd_tau.count)::Vector{Float64}
    Pi_vec       = Vector{Float64}(cartrd_tau.Π)::Vector{Float64}
    
    # Permutes array dimensions to map the parameter index to the first dimension.
    dccp_dmp_perm      = Array{Float64, 3}(permutedims(dccp_dmp, (3, 1, 2)))::Array{Float64, 3}   
    dccpscrap_dmp_perm = Matrix{Float64}(permutedims(coalesce.(dccpscrap_dmp, .0), (2, 1)))::Matrix{Float64}
    daccp_dmp_perm     = Matrix{Float64}(permutedims(daccp_dmp, (2, 1)))::Matrix{Float64} 

    # Preallocates arrays for the score vector and probability derivatives.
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
        
        # Calculates the total derivative of the choice probability.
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
        
        # Computes weighting factors.
        inv_Pi      = 1.0 / Pi
        weight_grad = count * inv_Pi

        # Accumulates the score vector.
        for ip in 1:num_mp
            score_vec[ip] += weight_grad * dPi[ip]
        end
    end

    return score_vec
end

end