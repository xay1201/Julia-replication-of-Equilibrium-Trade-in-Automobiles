module MarketClear
    
using DataFrames, LinearAlgebra, QuantEcon, NLsolve, ForwardDiff, NonlinearSolve
using ModelParameters, Bellman, Utility, LogitModel, Derivative

"""
Calculates the conditional choice probabilities and scrap probabilities for a given price vector.

Parameters:
- `price_eq`: Vector of endogenous used car prices.
- `cnsm_type`: Integer representing the consumer type index.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `ccp`: Matrix of conditional choice probabilities.
- `ccp_scrap`: Vector of conditional scrap probabilities.
"""
function cal_eq_Π(price_eq::AbstractVector, cnsm_type::Int,
                  mp::ModelParameter, mi::ModelIndex)

    # Initialize default state conditions for Bellman iterations
    ic = Bellman.InitialCondition()

    # Calculate current utility, scrapping option values, and scrap choice probabilities
    (; u, opval_scrap, ccp_scrap) = Utility.cal_curr_util(price_eq, cnsm_type, mp, mi)

    # Compute the expected value function using the specified fixed-point solver
    ev = Bellman.cal_ev(Val(:NLsl), u, cnsm_type, ic, mp, mi)

    # Derive the conditional choice probabilities from the expected value function
    ccp = LogitModel.cal_cond_choi_prob(u, ev, mp, mi)
    
    return (; ccp, ccp_scrap)
end

"""
Solves for the equilibrium market clearing prices using the Trust Region method.

Parameters:
- `ic`: The InitialCondition struct.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `sol`: The solution object containing the equilibrium prices.
"""
function solve_price(ic::InitialCondition, mp::ModelParameter, mi::ModelIndex)
    
    # Define the objective function for the excess demand calculation
    f! = (F, u, p) -> begin
        (; ic, mp, mi) = p
        ed = cal_ed(u, ic, mp, mi)
        F .= ed
    end
    
    # Define the in-place Jacobian function for the optimization routine
    j! = (J, u, p) -> begin
        (; ic, mp, mi) = p
        ∂ed = cal_∂ed(u, ic, mp, mi)
        J .= ∂ed
    end

    # Setup the nonlinear function and problem configuration
    nlf = NonlinearFunction(f!; jac=j!)
    p = (; ic, mp, mi)
    nlp = NonlinearProblem(nlf, mp.price_init, p)
    
    # Execute the TrustRegion solver to find the market clearing prices
    sol = NonlinearSolve.solve(nlp, TrustRegion(),
            abstol = 1e-6,    
            reltol = 1e-6,    
            maxiters = 50, 
            ) 

    # Update the initial price vector in the parameter struct with the new solution
    mp.price_init = sol.u

    return sol
end

"""
Solves for the equilibrium market clearing prices using a specified NLsolve algorithm.

Parameters:
- `method`: Symbol indicating the NLsolve algorithm to use.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `res`: The solution object returned by NLsolve.
"""
function solve_price(method::Symbol, mp::ModelParameter, mi::ModelIndex)
    
    # Initialize state conditions
    ic = Bellman.InitialCondition()

    # Define the objective function wrapper for excess demand
    f! = (F, p) -> begin
        ed = cal_ed(p, ic, mp, mi)   
        F .= ed
    end

    # Define the Jacobian function wrapper
    j! = (J, p) -> begin
        ∂ed = cal_∂ed(p, ic, mp, mi)
        J .= ∂ed
    end

    # Define a combined function that evaluates both the objective and the Jacobian
    fj! = (F, J, p) -> begin
        (; ed, ∂ed) = cal_ed_∂ed(p, ic, mp, mi)    
        F .= ed
        J .= ∂ed
    end

    # Preallocate dummy arrays for the differentiable object construction
    F_dummy = similar(mp.price_init)
    N = length(mp.price_init)
    J_dummy = Matrix{eltype(mp.price_init)}(undef, N, N)
    df = OnceDifferentiable(f!, j!, fj!, mp.price_init, F_dummy, J_dummy)

    # Execute the NLsolve routine using the requested method
    res = nlsolve(df, mp.price_init, method = method,  
                 iterations = 1000,      
                 show_trace = true,      
                 ftol = 1e-10)
                 
    return res
end

"""
Calculates the aggregate excess demand vector across all consumer types.

Parameters:
- `price_init`: Vector of initial or current endogenous prices.
- `ic`: The InitialCondition struct.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `ed`: The aggregated excess demand vector.
"""
function cal_ed(price_init::AbstractVector, ic::InitialCondition, 
                mp::ModelParameter, mi::ModelIndex)
    
    # Preallocate the aggregate excess demand array
    N = mi.num_endoprice
    ed = zeros(eltype(price_init), N)

    # Iterate through all consumer types to accumulate the weighted demand
    for i in 1:mp.num_cnsm_type
        ed_cm = cal_ed(price_init, i, ic, mp, mi)
        weight = mp.share_cnsm_type[i]
        ed .+= ed_cm .* weight
    end
    
    return ed
end

"""
Calculates the excess demand vector for a specific consumer type.

Parameters:
- `price_init`: Vector of initial or current endogenous prices.
- `cnsm_type`: Integer representing the consumer type index.
- `ic`: The InitialCondition struct.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `ed_cm`: The excess demand vector for the specified consumer type.
"""
function cal_ed(price_init::AbstractVector, cnsm_type::Int, ic::InitialCondition, 
                    mp::ModelParameter, mi::ModelIndex)
    
    # Fetch physical aging transition matrices
    (; aging_mat, aging_mat_trd) = Bellman.cal_aging_mat(mp, mi)

    # Calculate choice-specific utilities
    (; u, opval_scrap, ccp_scrap) = Utility.cal_curr_util(price_init, cnsm_type, mp, mi)

    # Update expected values and choice probabilities
    ev = Bellman.cal_ev(Val(:NLsl), u, cnsm_type, ic, mp, mi)
    ic.ev_init[:, cnsm_type] .= ev
    ccp = LogitModel.cal_cond_choi_prob(u, ev, mp, mi)

    # Compute transition probabilities based on consumer decisions
    (; tra_trd, tra_keep, tra_all) = Bellman.cal_tra(ccp, mi)
    (; ctp, q) = Bellman.cal_ctp(tra_all, aging_mat, mi)

    # Calculate the net excess demand (purchases minus retained supply)
    ed_cm = tra_trd[:, mi.excluk_index]' * q .- (1 .- ccp[mi.excluk_index, mi.keep_index]) .*
            (1 .- ccp_scrap[mi.excluk_index]) .* q[mi.excluk_index]
            
    return ed_cm
end

"""
Calculates the aggregate Jacobian matrix of the excess demand across all consumer types.

Parameters:
- `price_init`: Vector of initial or current endogenous prices.
- `ic`: The InitialCondition struct.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `∂ed`: The aggregated Jacobian matrix of excess demand.
"""
function cal_∂ed(price_init::AbstractVector, ic::InitialCondition, 
                 mp::ModelParameter, mi::ModelIndex)
    
    # Preallocate the aggregate Jacobian matrix
    N = mi.num_endoprice
    ∂ed = zeros(eltype(price_init), N, N)

    # Accumulate the weighted Jacobian for each consumer segment
    for i in 1:mp.num_cnsm_type
        ∂ed_cm = cal_∂ed(price_init, i, ic, mp, mi)
        weight = mp.share_cnsm_type[i]
        ∂ed .+= ∂ed_cm .* weight
    end
    
    return ∂ed
end

"""
Calculates the Jacobian matrix of the excess demand for a specific consumer type.

Parameters:
- `price_init`: Vector of initial or current endogenous prices.
- `cnsm_type`: Integer representing the consumer type index.
- `ic`: The InitialCondition struct.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `∂ed_cm`: The Jacobian matrix of excess demand for the specified consumer type.
"""
function cal_∂ed(price_init::AbstractVector, cnsm_type::Int, ic::InitialCondition, 
                 mp::ModelParameter, mi::ModelIndex)
    
    # Fetch matrices mapping aging logic
    (; aging_mat, aging_mat_trd) = Bellman.cal_aging_mat(mp, mi)

    # Derive baseline utilities and probabilities
    (; u, opval_scrap, ccp_scrap) = Utility.cal_curr_util(price_init, cnsm_type, mp, mi)
    ev = Bellman.cal_ev(Val(:NLsl), u, cnsm_type, ic, mp, mi)
    ic.ev_init[:, cnsm_type] .= ev
    ccp = LogitModel.cal_cond_choi_prob(u, ev, mp, mi)

    # Formulate transition frameworks
    (; tra_trd, tra_keep, tra_all) = Bellman.cal_tra(ccp, mi)
    (; ctp, q) = Bellman.cal_ctp(tra_all, aging_mat, mi)
    
    # Extract the Jacobian of excess demand via the derivative suite
    J = Derivative.cal_all_∂p(ccp, ccp_scrap, ctp, aging_mat, aging_mat_trd, cnsm_type, mp, mi)
    ∂ed_cm = J.∂ed∂p

    return ∂ed_cm
end

"""
Calculates both the aggregate excess demand vector and its Jacobian matrix simultaneously.

Parameters:
- `price_init`: Vector of initial or current endogenous prices.
- `ic`: The InitialCondition struct.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- A NamedTuple containing the aggregated excess demand vector (`ed`) and its Jacobian matrix (`∂ed`).
"""
function cal_ed_∂ed(price_init::AbstractVector, ic::InitialCondition, 
                 mp::ModelParameter, mi::ModelIndex)

    # Preallocate target vectors and matrices
    N = mi.num_endoprice
    ed = zeros(eltype(price_init), N)
    ∂ed = zeros(eltype(price_init), N, N)

    # Accumulate scaled metrics iteratively mapping each consumer type
    for i in 1:mp.num_cnsm_type
        res = cal_ed_∂ed(price_init, i, ic, mp, mi)
        weight = mp.share_cnsm_type[i]
        
        ed .+= res.ed_cm .* weight
        ∂ed .+= res.∂ed_cm .* weight
    end
  
    return (; ed, ∂ed)
end

"""
Calculates the excess demand vector and its Jacobian matrix for a specific consumer type simultaneously.

Parameters:
- `price_init`: Vector of initial or current endogenous prices.
- `cnsm_type`: Integer representing the consumer type index.
- `ic`: The InitialCondition struct.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- A NamedTuple containing the excess demand vector (`ed_cm`) and its Jacobian matrix (`∂ed_cm`) for the specified consumer type.
"""
function cal_ed_∂ed(price_init::AbstractVector, cnsm_type::Int, ic::InitialCondition, 
                    mp::ModelParameter, mi::ModelIndex)
    
    # Obtain aging parameters
    (; aging_mat, aging_mat_trd) = Bellman.cal_aging_mat(mp, mi)

    # Re-evaluate baseline choices and values under current prices
    (; u, opval_scrap, ccp_scrap) = Utility.cal_curr_util(price_init, cnsm_type, mp, mi)
    ev = Bellman.cal_ev(Val(:NLsl), u, cnsm_type, ic, mp, mi)
    ic.ev_init[:, cnsm_type] .= ev
    ccp = LogitModel.cal_cond_choi_prob(u, ev, mp, mi)

    # Synthesize the state distributions and transition matrices
    (; tra_trd, tra_keep, tra_all) = Bellman.cal_tra(ccp, mi)
    (; ctp, q) = Bellman.cal_ctp(tra_all, aging_mat, mi)
    
    # Calculate standalone excess demand formulation
    ed_cm = tra_trd[:, mi.excluk_index]' * q .- (1 .- ccp[mi.excluk_index, mi.keep_index]) .*
            (1 .- ccp_scrap[mi.excluk_index]) .* q[mi.excluk_index]

    # Calculate corresponding Jacobian derivations
    J = Derivative.cal_all_∂p(ccp, ccp_scrap, ctp, aging_mat, aging_mat_trd, cnsm_type, mp, mi)
    ∂ed_cm = J.∂ed∂p

    return (; ed_cm, ∂ed_cm)
end

# function solve_price(mp::ModelParameter, mi::ModelIndex)
#     
#     # Initialize the condition struct
#     ic = Bellman.InitialCondition()
#     wrapper_f! = (F, p) -> begin
#         ed = cal_ed(p, ic, mp, mi)   
#         F .= ed
#     end
#     
#     # Execute the nlsolve algorithm utilizing forward differentiation
#     res = nlsolve(wrapper_f!, mp.price_init, show_trace=true, autodiff=:forward, ftol=1e-8)
#     return res
# end

# function cal_ed(price_init::AbstractVector, ic::InitialCondition, 
#                 mp::ModelParameter, mi::ModelIndex)
#     
#     # Map and reduce excess demand calculations across all consumer segments
#     ed_cm = mapreduce((x -> cal_ed(price_init, x, ic, mp, mi)),
#                             hcat, 1:mp.num_cnsm_type)
#     ed = ed_cm * mp.share_cnsm_type
#
#     return ed
# end

# function cal_ed(price_init::AbstractVector, cnsm_type::Int, ic::InitialCondition, 
#                         mp::ModelParameter, mi::ModelIndex)
#     
#     # Obtain the aging transition matrix
#     (; aging_mat) = Bellman.cal_aging_mat(mp, mi)
#
#     # Calculate current utility and probabilities
#     (; u, opval_scrap, ccp_scrap) = Utility.cal_curr_util(price_init, cnsm_type, mp, mi)
#
#     # Update the initial expected value state
#     ev = Bellman.cal_ev(u, cnsm_type, ic, mp, mi)
#     ic.ev_init[:, cnsm_type] .= ForwardDiff.value.(ev);
#
#     # Generate choice probabilities from the updated expected values
#     ccp = LogitModel.cal_cond_choi_prob(u, ev, mp, mi)
#
#     # Compute transition matrices across specific states
#     (; tra_trd, tra_keep, tra_all) = Bellman.cal_tra(ccp, mi)
#
#     # Generate the final stationary distribution and conditional transitions
#     (; ctp, q) = Bellman.cal_ctp(tra_all, aging_mat, mi)
#
#     # Evaluate excess demand for the subset
#     ed_cm = tra_trd[:, mi.excluk_index]' * q .- (1 .- ccp[mi.excluk_index, mi.keep_index]) .*
#             (1 .- ccp_scrap[mi.excluk_index]) .* q[mi.excluk_index]
#
#     return ed_cm
# end

end