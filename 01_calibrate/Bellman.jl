module Bellman

using DataFrames, LinearAlgebra, SparseArrays, QuantEcon, NLsolve
using ModelParameters, Tools

export InitialCondition

"""
Stores the initial guess matrix for the expected value function.

Fields:
- `ev_init`: A matrix storing the initial expected values for the value function iteration.
"""
Base.@kwdef mutable struct InitialCondition
    ev_init::Matrix{Float64} = ones(101, 8)
end

"""
Calculates the conditional transition probability and the stationary distribution of cars.

Parameters:
- `tra_all`: The combined transition matrix for all decisions.
- `aging_mat`: The physical aging transition matrix.
- `mi`: The ModelIndex struct.

Returns:
- `ctp`: The conditional transition probability matrix.
- `q`: The stationary distribution vector of the car fleet.
"""
function cal_ctp(tra_all::AbstractMatrix, aging_mat::AbstractMatrix, mi::ModelIndex)

    # Compute conditional transition probability
    ctp = tra_all * aging_mat
    ctp = ctp ./ sum(ctp, dims=2)

    # Compute stationary distribution of car fleet
    mc = MarkovChain(ctp)
    q = stationary_distributions(mc)[1]

    return (;ctp, q)
end

"""
Calculates the expected value function using the NLsolve fixed-point iteration algorithm.

Parameters:
- `::Val{:NLsl}`: Value type for method dispatch.
- `u`: The current utility matrix.
- `cnsm_type`: The index of the consumer type.
- `ic`: The InitialCondition struct.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `res.zero`: The converged expected value vector.
"""
function cal_ev(::Val{:NLsl}, u::AbstractMatrix, cnsm_type::Int,
                ic::InitialCondition, mp::ModelParameter, mi::ModelIndex)

    # Define the Bellman operator closure
    iter_ev = ev -> cal_ev(u, ev, mp, mi)
    
    # Solve for the fixed point
    res = fixedpoint(iter_ev, ic.ev_init[:, cnsm_type], m=5, ftol=1e-8);
    return res.zero
end

"""
Calculates the expected value function using the QuantEcon fixed-point iteration algorithm.

Parameters:
- `::Val{:QtEc}`: Value type for method dispatch.
- `u`: The current utility matrix.
- `cnsm_type`: The index of the consumer type.
- `ic`: The InitialCondition struct.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `ev`: The converged expected value vector.
"""
function cal_ev(::Val{:QtEc}, u::AbstractMatrix, cnsm_type::Int,
                ic::InitialCondition, mp::ModelParameter, mi::ModelIndex)

    # Define the Bellman operator closure
    iter_ev = ev -> cal_ev(u, ev, mp, mi)
    
    # Solve for the fixed point
    ev = compute_fixed_point(iter_ev, ic.ev_init[:, cnsm_type], err_tol=1e-12, max_iter=1000);
    return ev
end

"""
Calculates the expected value function using a custom fixed-point iteration with default initialization.

Parameters:
- `u`: The current utility matrix.
- `cnsm_type`: The index of the consumer type.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `ev`: The converged expected value vector.
"""
function cal_ev(u::AbstractMatrix, cnsm_type::Int,
                mp::ModelParameter, mi::ModelIndex)

    # Define the Bellman operator closure
    iter_ev = ev -> cal_ev(u, ev, mp, mi)

    # Solve for the fixed point using a vector of ones as the starting point
    ev = fix_point(iter_ev, ones(mi.num_state), err_tol=1e-12, max_iter=1000)                          
    return ev
end

"""
Calculates the expected value function using a custom fixed-point iteration with specific initial conditions.

Parameters:
- `u`: The current utility matrix.
- `cnsm_type`: The index of the consumer type.
- `ic`: The InitialCondition struct.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `ev`: The converged expected value vector.
"""
function cal_ev(u::AbstractMatrix, cnsm_type::Int,
                ic::InitialCondition, mp::ModelParameter, mi::ModelIndex)

    # Define the Bellman operator closure
    iter_ev = ev -> cal_ev(u, ev, mp, mi)

    # Solve for the fixed point using the specified initial condition
    ev = fix_point(iter_ev, ic.ev_init[:, cnsm_type], err_tol=1e-12, max_iter=1000)                          
    return ev
end

"""
Performs a single Bellman iteration step to update the expected value for each state.

Parameters:
- `util`: The current utility matrix.
- `ev`: The expected value vector from the previous iteration.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `ev_new`: The updated expected value vector.
"""
function cal_ev(util::AbstractMatrix, ev::AbstractVector,
                mp::ModelParameter, mi::ModelIndex)
    
    # Calculate choice-specific value functions
    (; v) = cal_deci_val(util, ev, mp, mi)

    # Compute expected value of each state using the logsum formula
    ev_new = logsum.(eachrow(coalesce.(v, -Inf)), mp.sigma)
    return ev_new
end

"""
Computes the fixed point of a given function using successive approximations.

Parameters:
- `f`: The function representing the contraction mapping.
- `ev`: The initial guess vector.
- `err_tol`: The error tolerance for convergence (keyword).
- `max_iter`: The maximum number of iterations (keyword).

Returns:
- `ev_new`: The fixed-point vector.
"""
function fix_point(f::Function, ev::AbstractVector; err_tol=1e-8, max_iter=1000)
    
    for i in 1:max_iter
        ev_new = f(ev)
        if maximum(abs.(ev_new .- ev)) < err_tol
            return ev_new
        end
        ev = ev_new
    end

    error("no convergence after $max_iter iterations")
end

"""
Calculates the transition probability matrices for trading, keeping, and overall decisions.

Parameters:
- `ccp`: The conditional choice probability matrix.
- `mi`: The ModelIndex struct.

Returns:
- `tra_trd`: Transition matrix representing trade and purge decisions.
- `tra_keep`: Diagonal transition matrix representing keep decisions.
- `tra_all`: The combined transition matrix for all decisions.
"""
function cal_tra(ccp::AbstractMatrix, mi::ModelIndex)
    
    # Extract trade and purge probabilities
    tra_trd = ccp[:, vcat(mi.deci_trd, mi.purge_index)[mi.col_noacc]]
    
    # Extract keep probabilities
    tra_keep = Diagonal(ccp[:, mi.keep_index])
    
    # Combine transition matrices
    tra_all = tra_trd .+ tra_keep

    return (; tra_trd, tra_keep, tra_all)
end

"""
Calculates the choice-specific value functions for keeping, trading, and purging decisions.

Parameters:
- `util`: The utility matrix.
- `ev`: The expected value vector.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `v`: The choice-specific value function matrix.
- `aging_mat`: The physical aging transition matrix.
"""
function cal_deci_val(util::AbstractMatrix, ev::AbstractVector,
                       mp::ModelParameter, mi::ModelIndex)
    
    v = Matrix{Union{eltype(util), Missing}}(undef, mi.num_state, mi.num_decision)

    # Compute physical aging and accident probabilities
    (; aging_mat, acc_prob) = cal_aging_mat(mp, mi)

    # Calculate expected value for owning a car in the next period considering accidents
    ev_car_next = (1 .- acc_prob) .* ev[mi.sta_owncar] .+ acc_prob .* ev[mi.sta_case_scrp]

    # Evaluate keep decision
    v[mi.excluk_index, mi.keep_index] .= util[mi.excluk_index, mi.keep_index] .+ 
                                         mp.beta .* ev_car_next[mi.excluk_index .+ 1]
    v[mi.cluk_index, mi.keep_index] .= missing
    v[mi.nocar_index, mi.keep_index] = missing

    # Evaluate trade decision
    v[:, mi.deci_trd] .= util[:, mi.deci_trd] .+ mp.beta .* ev_car_next'

    # Evaluate purge decision
    v[:, mi.purge_index] = util[:, mi.purge_index] .+ mp.beta * ev[mi.nocar_index]

    return (; v, aging_mat)
end

"""
Constructs the physical aging transition matrices and calculates accident probabilities.

Parameters:
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `aging_mat`: The transition matrix for physical aging of retained cars.
- `aging_mat_trd`: The transition matrix for physical aging of traded cars.
- `acc_prob`: A vector of accident probabilities for each car state.
"""
function cal_aging_mat(mp::ModelParameter, mi::ModelIndex)

    # Compute accident probability for all valid car states
    acc_prob = cal_acc_prob.(mi.pstrd_index[mi.sta_owncar, :type], 
                             mi.pstrd_index[mi.sta_owncar, :age],
                             Ref(mp), Ref(mi))::Vector{Float64}

    # Set accident probability to 1.0 for cars reaching the maximum age limit
    i = subset(groupby(mi.pstrd_index, :type), 
                       :age => x -> (x.>=0) .& (x.==maximum(x))
                       ).pstrd_index
    acc_prob[i] .= 1.0

    # Generate sparse matrices for aging transitions
    aging_mat = (mi.Q_noacc .+ mi.dQ .* vcat(acc_prob, 1)[mi.col_noacc])::SparseMatrixCSC{Float64, Int64}
    aging_mat_trd = (mi.F_noacc + mi.dF .* vcat(acc_prob, 1))::SparseMatrixCSC{Float64, Int64}
    
    return (; aging_mat, aging_mat_trd, acc_prob)
end

"""
Computes the probability of a car being in an accident based on its type and age.

Parameters:
- `car_type`: The index of the car type.
- `car_age`: The current age of the car.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- `acc_prob`: The calculated probability of an accident.
"""
function cal_acc_prob(car_type::Int, car_age::Int, 
                      mp::ModelParameter, mi::ModelIndex)
    
    # Identify if an inspection is required in the current year
    inspection = iseven(car_age) && car_age >= 4

    # Calculate logit index for accident probability
    acc_val = mp.acc_0[car_type] + mp.acc_age[car_type] * car_age + mp.acc_even[car_type] * inspection
    acc_prob = 1 / (1 + exp(-acc_val))
    
    return acc_prob
end

end