module Derivative

using LinearAlgebra, SparseArrays, QuantEcon, ComponentArrays, ForwardDiff
using ModelParameters, Bellman, Utility

# ==============================================================================
# Part 1: Partial Derivatives with respect to Prices (p)
# ==============================================================================

"""
Calculates all partial derivatives with respect to prices.

Parameters:
- `ccp`: The conditional choice probability matrix.
- `ccp_scrap`: The conditional choice probability vector for scrapping.
- `ctp`: The conditional transition probability matrix.
- `aging_mat`: The physical aging transition matrix for retained cars.
- `aging_mat_trd`: The physical aging transition matrix for traded cars.
- `cnsm_type`: The index of the consumer type.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- A NamedTuple containing the partial derivatives of utility, scrap probability, expected value, choice-specific value, choice probabilities, transition probabilities, stationary distribution, and excess demand with respect to prices.
"""
function cal_all_∂p(ccp::AbstractMatrix, ccp_scrap::AbstractVector, ctp::AbstractMatrix,
                    aging_mat::AbstractMatrix, aging_mat_trd::AbstractMatrix, cnsm_type::Int,
                    mp::ModelParameter, mi::ModelIndex)
    
    (; ∂u∂p, ∂ccpscrap∂p) = cal_∂u_∂p(ccp_scrap, cnsm_type, mp, mi)
    ∂ev∂p  = cal_∂ev_∂p(∂u∂p, ccp, ctp, mp, mi)
    ∂v∂p   = cal_∂v_∂p(∂u∂p, ∂ev∂p, aging_mat, aging_mat_trd, mp, mi)
    ∂ccp∂p = cal_∂ccp_∂p(∂v∂p, ccp, mp)
    ∂ctp∂p = cal_∂ctp_∂p(∂ccp∂p, aging_mat, mp, mi)
    (; q, ∂q∂p) = cal_∂q_∂p(ctp, ∂ctp∂p)
    ∂ed∂p  = cal_∂ed_∂p(ccp, ∂ccp∂p, ccp_scrap, ∂ccpscrap∂p, q, ∂q∂p, mi)
    
    return (; ∂u∂p, ∂ccpscrap∂p, ∂ev∂p, ∂v∂p, ∂ccp∂p, ∂ctp∂p, q, ∂q∂p, ∂ed∂p)
end

"""
Calculates the partial derivative of excess demand with respect to prices.

Parameters:
- `ccp`: The conditional choice probability matrix.
- `∂ccp∂p`: The partial derivative of CCP with respect to prices.
- `ccp_scrap`: The conditional choice probability vector for scrapping.
- `∂ccpscrap∂p`: The partial derivative of scrap CCP with respect to prices.
- `q`: The stationary distribution vector.
- `∂q∂p`: The partial derivative of the stationary distribution with respect to prices.
- `mi`: The ModelIndex struct.

Returns:
- `∂ed∂p`: The partial derivative matrix of excess demand.
"""
function cal_∂ed_∂p(ccp::AbstractMatrix, ∂ccp∂p::AbstractArray, ccp_scrap::AbstractVector,
                    ∂ccpscrap∂p::AbstractMatrix, q::AbstractVector, ∂q∂p::AbstractMatrix, 
                    mi::ModelIndex)
    
    ∂ed∂p = zeros(mi.num_endoprice, mi.num_endoprice)
    for i in 1:mi.num_endoprice
        # Derivative of demand
        @views ∂dem∂p = ∂ccp∂p[:, mi.usedcar_index, i]' * q .+ ccp[:, mi.usedcar_index]' * ∂q∂p[:, i]
        
        # Derivative of supply
        @views A = ccp[mi.excluk_index, mi.keep_index]
        @views ∂A∂p = ∂ccp∂p[mi.excluk_index, mi.keep_index, i]
        
        @views B = ccp_scrap[mi.excluk_index]
        @views ∂B∂p = ∂ccpscrap∂p[mi.excluk_index, i]
        
        @views C = q[mi.excluk_index]
        @views ∂C∂p = ∂q∂p[mi.excluk_index, i]

        ∂sup∂p = (∂A∂p .* B .+ A .* ∂B∂p .- ∂A∂p .- ∂B∂p) .* C .+ (1 .- A) .* (1 .- B) .* ∂C∂p

        ∂ed∂p[:, i] = ∂dem∂p .- ∂sup∂p
    end
    return ∂ed∂p
end

"""
Calculates the partial derivative of the stationary distribution with respect to prices.

Parameters:
- `ctp`: The conditional transition probability matrix.
- `∂ctp∂p`: The partial derivative of the conditional transition probability with respect to prices.

Returns:
- `q`: The stationary distribution vector.
- `∂q∂p`: The partial derivative matrix of the stationary distribution.
"""
function cal_∂q_∂p(ctp::AbstractMatrix, ∂ctp∂p::AbstractArray)
    
    # Calculate stationary distribution
    mc = MarkovChain(ctp)
    q = stationary_distributions(mc)[1]
    
    # Calculate partial derivative of stationary distribution
    n = size(ctp, 1)
    m = size(∂ctp∂p, 3)

    M = I - ctp'
    M[end, :] .= 1.0

    M_fact = lu!(M)

    B_mat = zeros(eltype(ctp), n, m)
    for k in 1:m
        @views B_mat[:, k] = ∂ctp∂p[:, :, k]' * q
    end
    B_mat[end, :] .= .0

    ∂q∂p = M_fact \ B_mat

    return (; q, ∂q∂p)
end

"""
Calculates the partial derivative of the conditional transition probability with respect to prices.

Parameters:
- `∂ccp∂p`: The partial derivative of the conditional choice probability with respect to prices.
- `aging_mat`: The physical aging transition matrix.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `∂ctp∂p`: The partial derivative array of the conditional transition probability.
"""
function cal_∂ctp_∂p(∂ccp∂p::AbstractArray, aging_mat::AbstractMatrix, mp::ModelParameter, mi::ModelIndex)
    
    ∂ctp∂p = zeros(mi.num_state, mi.num_state, mi.num_endoprice)

    ind = vcat(mi.deci_trd, mi.purge_index)[mi.col_noacc]
    for i in 1:mi.num_endoprice
        ∂ctp∂p[:, :, i] .= ∂ccp∂p[:, mi.keep_index, i] .* aging_mat .+ ∂ccp∂p[:, ind, i] * aging_mat
    end
    return ∂ctp∂p
end

"""
Calculates the partial derivative of the conditional choice probability with respect to prices.

Parameters:
- `∂v∂p`: The partial derivative of the choice-specific value function with respect to prices.
- `ccp`: The conditional choice probability matrix.
- `mp`: The ModelParameter struct.

Returns:
- `∂ccp∂p`: The partial derivative array of the conditional choice probability.
"""
function cal_∂ccp_∂p(∂v∂p::AbstractArray, ccp::AbstractMatrix, mp::ModelParameter)
    
    ∂logccp∂p = (∂v∂p .- sum(∂v∂p .* ccp, dims=2)) ./ mp.sigma
    ∂ccp∂p = ccp .* ∂logccp∂p

    return ∂ccp∂p
end

"""
Calculates the partial derivative of the choice-specific value function with respect to prices.

Parameters:
- `∂u∂p`: The partial derivative of the utility function with respect to prices.
- `∂ev∂p`: The partial derivative of the expected value function with respect to prices.
- `aging_mat`: The physical aging transition matrix for retained cars.
- `aging_mat_trd`: The physical aging transition matrix for traded cars.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `∂v∂p`: The partial derivative array of the choice-specific value function.
"""
function cal_∂v_∂p(∂u∂p::AbstractArray, ∂ev∂p::AbstractArray, aging_mat::AbstractMatrix, aging_mat_trd::AbstractMatrix,
                   mp::ModelParameter, mi::ModelIndex)
    
    # Initialize output array
    ∂v∂p = zeros(mi.num_state, mi.num_decision, mi.num_endoprice)

    # Evaluate keep decision for non-clunker cars
    ∂v∂p[mi.excluk_index, mi.keep_index, :] = ∂u∂p[mi.excluk_index, mi.keep_index, :] .+ mp.beta .* (aging_mat * ∂ev∂p)[mi.excluk_index, :]
    
    # Evaluate trade and purge decisions
    trd_purge = vcat(mi.deci_trd, mi.purge_index)
    ∂v∂p[:, trd_purge, :] = ∂u∂p[:, trd_purge, :] .+ mp.beta .* reshape(aging_mat_trd * ∂ev∂p, (1, mi.num_state, mi.num_endoprice))

    return ∂v∂p
end

"""
Calculates the partial derivative of the expected value function with respect to prices.

Parameters:
- `∂u∂p`: The partial derivative of utility with respect to prices.
- `ccp`: The conditional choice probability matrix.
- `ctp`: The conditional transition probability matrix.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `∂ev∂p`: The partial derivative matrix of the expected value function.
"""
function cal_∂ev_∂p(∂u∂p::AbstractArray, ccp::AbstractMatrix, ctp::AbstractMatrix, mp::ModelParameter, mi::ModelIndex)

    ∂bellman∂p = zeros(mi.num_state, mi.num_endoprice)
    for j in 1:mi.num_decision
        @views ∂bellman∂p .+= ∂u∂p[:, j, :] .* ccp[:, j]
    end

    ∂ev∂p = (I - mp.beta * ctp) \ ∂bellman∂p
    return ∂ev∂p
end

"""
Calculates the partial derivative of utility and scrap probability with respect to prices.

Parameters:
- `ccp_scrap`: The conditional choice probability vector for scrapping.
- `cnsm_type`: The index of the consumer type.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `∂u∂p`: The partial derivative array of utility.
- `∂ccpscrap∂p`: The partial derivative matrix of the scrap conditional choice probability.
"""
function cal_∂u_∂p(ccp_scrap::AbstractVector, cnsm_type::Int, mp::ModelParameter, mi::ModelIndex)
    
    # Partial derivative of buying prices
    ∂pbuy∂p = zeros(mi.num_decision, mi.num_endoprice)
    @inbounds for (i, j) in enumerate(mi.usedcar_index)
        ∂pbuy∂p[j, i] = 1 + mp.trdcst_buy_per
    end

    # Partial derivative of selling prices
    ∂psell∂p = zeros(mi.num_state, mi.num_endoprice)
    @inbounds for (i, j) in enumerate(mi.excluk_index)
        ∂psell∂p[j, i] = 1 - mp.trdcst_sell_per
    end

    # Compute utility derivatives
    ∂u∂p = mp.μ[cnsm_type] .* (reshape(∂psell∂p .* (1 .- coalesce.(ccp_scrap, .0)), (mi.num_state, 1, mi.num_endoprice)) .- 
                               reshape(∂pbuy∂p, (1, mi.num_decision, mi.num_endoprice)))
          
    ∂u∂p[:, mi.keep_index, :] .= 0

    # Compute scrap choice probability derivatives
    ∂ev_scrap∂p = -ccp_scrap .* ∂psell∂p .* mp.μ[cnsm_type]
    ∂ccpscrap∂p = (1 .- ccp_scrap) .* ∂ev_scrap∂p ./ mp.sigma_s

    return (; ∂u∂p, ∂ccpscrap∂p)
end

# ==============================================================================
# Part 2: Partial Derivatives with respect to Model Parameters (mp)
# ==============================================================================

"""
Calculates all partial derivatives with respect to structural model parameters.

Parameters:
- `pvec`: The flattened parameter vector.
- `cnsm_type`: The index of the consumer type.
- `ccp`: The conditional choice probability matrix.
- `ccp_scrap`: The conditional choice probability vector for scrapping.
- `ctp`: The conditional transition probability matrix.
- `aging_mat`: The physical aging transition matrix.
- `aging_mat_trd`: The physical aging transition matrix for traded cars.
- `tra_all`: The combined transition matrix for all decisions.
- `ic`: The InitialCondition struct.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- A NamedTuple containing the partial derivatives with respect to model parameters.
"""
function cal_all_∂mp(pvec::ComponentArray, cnsm_type::Int, ccp::AbstractMatrix, ccp_scrap::AbstractVector, 
                     ctp::AbstractMatrix, aging_mat::AbstractMatrix, aging_mat_trd::AbstractMatrix, 
                     tra_all::AbstractMatrix, ic::InitialCondition, mp::ModelParameter, 
                     mi::ModelIndex)
    
    ∂accp∂mp = cal_∂accp_∂mp(pvec, mp, mi)
    (; ∂u∂mp, ∂ccpscrap∂mp) = cal_∂u_∂mp(pvec, cnsm_type, mp, mi)
    
    ∂ev∂mp  = cal_∂ev_∂mp(∂u∂mp, ∂accp∂mp, ccp, ctp, tra_all, cnsm_type, ic, mp, mi)
    ∂v∂mp   = cal_∂v_∂mp(∂u∂mp, ∂ev∂mp, ∂accp∂mp, aging_mat, aging_mat_trd, cnsm_type, ic, mp, mi)
    ∂ccp∂mp = cal_∂ccp_∂mp(∂v∂mp, ccp, mp)
    ∂ctp∂mp = cal_∂ctp_∂mp(∂ccp∂mp, ∂accp∂mp, tra_all, aging_mat, mp, mi)
    (; q, ∂q∂mp) = cal_∂q_∂mp(ctp, ∂ctp∂mp)
    ∂ed∂mp  = cal_∂ed_∂mp(ccp, ∂ccp∂mp, ccp_scrap, ∂ccpscrap∂mp, q, ∂q∂mp, mi)
    
    return (; ∂accp∂mp, ∂u∂mp, ∂ccpscrap∂mp, ∂ev∂mp, ∂v∂mp, ∂ccp∂mp, ∂ctp∂mp, q, ∂q∂mp, ∂ed∂mp)
end

"""
Calculates the partial derivative of accident probabilities with respect to model parameters using ForwardDiff.

Parameters:
- `pvec`: The flattened parameter vector.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `∂accp∂mp`: The partial derivative matrix of accident probabilities.
"""
function cal_∂accp_∂mp(pvec::ComponentArray, mp::ModelParameter, mi::ModelIndex)
    
    acc_warp = p -> begin
        mp_new = ModelParameters.update_mp(mp, p)
        return Bellman.cal_acc_prob.(mi.pstrd_index[mi.sta_owncar, :type], 
                                     mi.pstrd_index[mi.sta_owncar, :age],
                                     Ref(mp_new), Ref(mi))
    end
    ∂accp∂mp = vcat(ForwardDiff.jacobian(acc_warp, pvec), zeros(1, mi.num_mp))::Matrix{Float64}
    return ∂accp∂mp
end

"""
Calculates the partial derivative of utility and scrap probabilities with respect to model parameters using ForwardDiff.

Parameters:
- `pvec`: The flattened parameter vector.
- `cnsm_type`: The index of the consumer type.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `∂u∂mp`: The partial derivative array of utility.
- `∂ccpscrap∂mp`: The partial derivative matrix of scrap choice probabilities.
"""
function cal_∂u_∂mp(pvec::ComponentArray, cnsm_type::Int, mp::ModelParameter, mi::ModelIndex)

    u_warp  = p -> begin
        mp_new = ModelParameters.update_mp(mp, p)
        (; u, ccp_scrap) = Utility.cal_curr_util(mp_new.price_init, cnsm_type, mp_new, mi)
        return hcat(u, ccp_scrap)
    end
    
    jac = coalesce.(ForwardDiff.jacobian(u_warp, pvec), .0) |>
          (x -> reshape(x, (mi.num_state, mi.num_decision+1, mi.num_mp)))
          
    ∂u∂mp = jac[:, 1:end-1, :]::Array{Float64, 3}
    ∂ccpscrap∂mp = jac[:, end, :]::Array{Float64, 2}
    return (; ∂u∂mp, ∂ccpscrap∂mp)
end

"""
Calculates the partial derivative of the expected value function with respect to model parameters.

Parameters:
- `∂u∂mp`: The partial derivative array of utility.
- `∂accp∂mp`: The partial derivative matrix of accident probabilities.
- `ccp`: The conditional choice probability matrix.
- `ctp`: The conditional transition probability matrix.
- `tra_all`: The combined transition matrix.
- `cnsm_type`: The index of the consumer type.
- `ic`: The InitialCondition struct.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `∂ev∂mp`: The partial derivative matrix of expected values.
"""
function cal_∂ev_∂mp(∂u∂mp::AbstractArray, ∂accp∂mp::AbstractMatrix, ccp::AbstractMatrix, ctp::AbstractMatrix,
                     tra_all::AbstractMatrix, cnsm_type::Int, ic::InitialCondition, mp::ModelParameter, mi::ModelIndex)
    
    ∂bellman∂mp = zeros(eltype(∂u∂mp), mi.num_state, mi.num_mp)

    for i in 1:mi.num_mp
        @views ∂u∂mp_slice = ∂u∂mp[:, :, i]
        @views ∂bellman∂mp[:, i] .= vec(sum(ccp .* ∂u∂mp_slice, dims=2))
    end

    diff_ev = mi.dQ * ic.ev_init[:, cnsm_type]
    @views ∂accp_keep∂mp = ∂accp∂mp[mi.col_noacc, :]
    
    acc_effect = diff_ev .* ∂accp_keep∂mp
    
    ∂bellman∂mp .+= mp.beta .* (tra_all * acc_effect)
    ∂ev∂mp = (I - mp.beta * ctp) \ ∂bellman∂mp::Matrix{Float64}

    return ∂ev∂mp
end

"""
Calculates the partial derivative of choice-specific value functions with respect to model parameters.

Parameters:
- `∂u∂mp`: The partial derivative array of utility.
- `∂ev∂mp`: The partial derivative matrix of expected values.
- `∂accp∂mp`: The partial derivative matrix of accident probabilities.
- `aging_mat`: The physical aging transition matrix.
- `aging_mat_trd`: The physical aging transition matrix for traded cars.
- `cnsm_type`: The index of the consumer type.
- `ic`: The InitialCondition struct.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `∂v∂mp`: The partial derivative array of choice-specific values.
"""
function cal_∂v_∂mp(∂u∂mp::AbstractArray, ∂ev∂mp::AbstractArray, ∂accp∂mp::AbstractMatrix, 
                    aging_mat::AbstractMatrix, aging_mat_trd::AbstractMatrix, cnsm_type::Int,
                    ic::InitialCondition, mp::ModelParameter, mi::ModelIndex)
    
    # Initialize output array
    ∂v∂mp = zeros(mi.num_state, mi.num_decision, mi.num_mp)

    # Evaluate keep decision for existing non-clunker cars
    @views ∂v∂mp[mi.excluk_index, mi.keep_index, :] = ∂u∂mp[mi.excluk_index, mi.keep_index, :] .+ mp.beta .* (aging_mat * ∂ev∂mp)[mi.excluk_index, :]
    
    # Evaluate trade and purge decisions
    trd_purge = vcat(mi.deci_trd, mi.purge_index)
    @views ∂v∂mp[:, trd_purge, :] = ∂u∂mp[:, trd_purge, :] .+ mp.beta .* reshape(aging_mat_trd * ∂ev∂mp, (1, mi.num_state, mi.num_mp))

    # Evaluate the effect of changing accident probabilities on expected values
    @views diff_ev = mi.dQ * ic.ev_init[:, cnsm_type]
    @views ∂accp_keep∂mp = ∂accp∂mp[mi.col_noacc, :]
    acc_effect = diff_ev .* ∂accp_keep∂mp  
    
    # Add accident effect to keep decisions
    ∂v∂mp[mi.excluk_index, mi.keep_index, :] .+= mp.beta .* acc_effect[mi.excluk_index, :]

    # Add accident effect to trade and purge decisions
    @views acc_effect_trd = mi.dF * ic.ev_init[:, cnsm_type] .* ∂accp∂mp
    ∂v∂mp[:, trd_purge, :] .+= mp.beta .* reshape(acc_effect_trd, (1, mi.num_state, mi.num_mp))

    return ∂v∂mp
end

"""
Calculates the partial derivative of the stationary distribution with respect to model parameters.

Parameters:
- `ctp`: The conditional transition probability matrix.
- `∂ctp∂mp`: The partial derivative array of conditional transition probabilities.

Returns:
- `q`: The stationary distribution vector.
- `∂q∂mp`: The partial derivative matrix of the stationary distribution.
"""
function cal_∂q_∂mp(ctp::AbstractMatrix, ∂ctp∂mp::AbstractArray)
    
    # Calculate stationary distribution
    mc = MarkovChain(ctp)
    q = stationary_distributions(mc)[1]
    
    # Calculate derivative
    n = size(ctp, 1)
    m = size(∂ctp∂mp, 3)

    M = I - ctp'
    M[end, :] .= 1.0

    M_fact = lu!(M)

    B_mat = zeros(eltype(ctp), n, m)
    for k in 1:m
        @views B_mat[:, k] = ∂ctp∂mp[:, :, k]' * q
    end
    B_mat[end, :] .= .0

    ∂q∂mp = M_fact \ B_mat

    return (; q, ∂q∂mp)
end

"""
Calculates the partial derivative of conditional transition probabilities with respect to model parameters.

Parameters:
- `∂ccp∂mp`: The partial derivative array of choice probabilities.
- `∂accp∂mp`: The partial derivative matrix of accident probabilities.
- `tra_all`: The combined transition matrix.
- `aging_mat`: The physical aging matrix.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `∂ctp∂mp`: The partial derivative array of conditional transition probabilities.
"""
function cal_∂ctp_∂mp(∂ccp∂mp::AbstractArray, ∂accp∂mp::AbstractMatrix, tra_all::AbstractMatrix,
                      aging_mat::AbstractMatrix, mp::ModelParameter, mi::ModelIndex)

    ∂ctp∂mp = zeros(mi.num_state, mi.num_state, mi.num_mp)

    ind = vcat(mi.deci_trd, mi.purge_index)[mi.col_noacc]
    for i in 1:mi.num_mp
        ∂ctp∂mp[:, :, i] .= ∂ccp∂mp[:, mi.keep_index, i] .* aging_mat .+ ∂ccp∂mp[:, ind, i] * aging_mat
        
        # Add the effect of changing transition probabilities
        @views dacc_i = ∂accp∂mp[mi.col_noacc, i]
        ∂ctp∂mp[:, :, i] .+= tra_all * (Diagonal(dacc_i) * mi.dQ)
    end
    return ∂ctp∂mp
end

"""
Calculates the partial derivative of conditional choice probabilities with respect to model parameters.

Parameters:
- `∂v∂mp`: The partial derivative array of choice-specific values.
- `ccp`: The conditional choice probability matrix.
- `mp`: The ModelParameter struct.

Returns:
- `∂ccp∂mp`: The partial derivative array of conditional choice probabilities.
"""
function cal_∂ccp_∂mp(∂v∂mp::AbstractArray, ccp::AbstractMatrix, mp::ModelParameter)
    
    ∂logccp∂mp = (∂v∂mp .- sum(∂v∂mp .* ccp, dims=2)) ./ mp.sigma
    ∂ccp∂mp = ccp .* ∂logccp∂mp

    return ∂ccp∂mp
end

"""
Calculates the partial derivative of excess demand with respect to model parameters.

Parameters:
- `ccp`: The conditional choice probability matrix.
- `∂ccp∂mp`: The partial derivative of choice probabilities w.r.t model parameters.
- `ccp_scrap`: The scrap conditional choice probability vector.
- `∂ccpscrap∂mp`: The partial derivative of scrap choice probabilities w.r.t model parameters.
- `q`: The stationary distribution vector.
- `∂q∂mp`: The partial derivative of the stationary distribution w.r.t model parameters.
- `mi`: The ModelIndex struct.

Returns:
- `∂ed∂mp`: The partial derivative matrix of excess demand.
"""
function cal_∂ed_∂mp(ccp::AbstractMatrix, ∂ccp∂mp::AbstractArray, ccp_scrap::AbstractVector,
                     ∂ccpscrap∂mp::AbstractMatrix, q::AbstractVector, ∂q∂mp::AbstractMatrix, 
                     mi::ModelIndex)
    
    ∂ed∂mp = zeros(mi.num_endoprice, mi.num_mp)
    for i in 1:mi.num_mp
        # Derivative of demand
        @views ∂dem∂mp = ∂ccp∂mp[:, mi.usedcar_index, i]' * q .+ ccp[:, mi.usedcar_index]' * ∂q∂mp[:, i]
         
        # Derivative of supply
        @views A = ccp[mi.excluk_index, mi.keep_index]
        @views ∂A∂mp = ∂ccp∂mp[mi.excluk_index, mi.keep_index, i]
        
        @views B = ccp_scrap[mi.excluk_index]
        @views ∂B∂mp = ∂ccpscrap∂mp[mi.excluk_index, i]
        
        @views C = q[mi.excluk_index]
        @views ∂C∂mp = ∂q∂mp[mi.excluk_index, i]

        ∂sup∂mp = (∂A∂mp .* B .+ A .* ∂B∂mp .- ∂A∂mp .- ∂B∂mp) .* C .+ (1 .- A) .* (1 .- B) .* ∂C∂mp

        ∂ed∂mp[:, i] = ∂dem∂mp .- ∂sup∂mp
    end
    return ∂ed∂mp
end

# ==============================================================================
# Part 3: Total Derivatives (d) combining partials
# ==============================================================================

"""
Computes the total derivatives combining partial derivatives over prices and parameters.

Parameters:
- `∂ed∂p`: Partial derivative of excess demand with respect to prices.
- `∂ed∂mp`: Partial derivative of excess demand with respect to model parameters.
- `∂ccp∂p`: Partial derivative of choice probabilities with respect to prices.
- `∂ccp∂mp`: Partial derivative of choice probabilities with respect to parameters.
- `∂ccpscrap∂p`: Partial derivative of scrap probabilities with respect to prices.
- `∂ccpscrap∂mp`: Partial derivative of scrap probabilities with respect to parameters.
- `∂accp∂mp`: Partial derivative of accident probabilities with respect to parameters.

Returns:
- A NamedTuple containing the total derivatives of prices, choice probabilities, scrap probabilities, and accident probabilities.
"""
function cal_total_deriv(∂ed∂p::AbstractMatrix, ∂ed∂mp::AbstractMatrix, 
                         ∂ccp∂p::AbstractArray, ∂ccp∂mp::AbstractArray,
                         ∂ccpscrap∂p::AbstractMatrix, ∂ccpscrap∂mp::AbstractMatrix,
                         ∂accp∂mp::AbstractMatrix)
    
    # 1. Total derivative of prices
    dp_dmp = -(∂ed∂p \ ∂ed∂mp)
    
    ns, nd, num_mp = size(∂ccp∂mp)
    num_endoprice = size(∂ccp∂p, 3)

    # 2. Total derivative of choice probability
    ∂ccp∂p_flat = reshape(∂ccp∂p, (ns * nd, num_endoprice))
    ∂ccp∂mp_flat = reshape(∂ccp∂mp, (ns * nd, num_mp))
    dccp_dmp_flat = ∂ccp∂p_flat * dp_dmp .+ ∂ccp∂mp_flat
    dccp_dmp = reshape(dccp_dmp_flat, (ns, nd, num_mp))

    # 3. Total derivative of Scrap conditional choice probability
    dccpscrap_dmp = ∂ccpscrap∂p * dp_dmp .+ ∂ccpscrap∂mp

    # 4. Total derivative of Accident Probability (which is price invariant)
    daccp_dmp = ∂accp∂mp

    return (; dp_dmp, dccp_dmp, dccpscrap_dmp, daccp_dmp)
end

end