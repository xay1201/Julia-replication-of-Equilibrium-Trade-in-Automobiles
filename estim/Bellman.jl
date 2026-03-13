module Bellman

using DataFrames, LinearAlgebra, SparseArrays, QuantEcon, NLsolve
using ModelParameters, Tools

export InitialCondition


Base.@kwdef mutable struct InitialCondition
    ev_init::Matrix{Float64} = ones(101, 8)
end


function cal_ctp(tra_all::AbstractMatrix, aging_mat::AbstractMatrix, mi::ModelIndex)

    # conditional transition probability
    ctp = tra_all * aging_mat
    ctp = ctp ./ sum(ctp, dims=2)

    # stationary distribution of car
    mc = MarkovChain(ctp)
    q = stationary_distributions(mc)[1]

    return (;ctp, q)
end


function cal_ev(::Val{:NLsl}, u::AbstractMatrix, cnsm_type::Int,
                ic::InitialCondition, mp::ModelParameter, mi::ModelIndex)

    # bellman operator
    iter_ev = ev -> cal_ev(u, ev, mp, mi)
    
    #
    res = fixedpoint(iter_ev, ic.ev_init[:, cnsm_type], m=5, ftol=1e-8);
    return res.zero
end


function cal_ev(::Val{:QtEc}, u::AbstractMatrix, cnsm_type::Int,
                ic::InitialCondition, mp::ModelParameter, mi::ModelIndex)

    # bellman operator
    iter_ev = ev -> cal_ev(u, ev, mp, mi)
    
    #
    ev = compute_fixed_point(iter_ev, ic.ev_init[:, cnsm_type], err_tol=1e-12, max_iter=1000);
    return ev
end


function cal_ev(u::AbstractMatrix, cnsm_type::Int,
                mp::ModelParameter, mi::ModelIndex)

    # bellman operator
    iter_ev = ev -> cal_ev(u, ev, mp, mi)

    # fixed point of expected value
    ev = fix_point(iter_ev, ones(mi.num_state), err_tol=1e-12, max_iter=1000)                          
    return ev
end


function cal_ev(u::AbstractMatrix, cnsm_type::Int,
                ic::InitialCondition, mp::ModelParameter, mi::ModelIndex)

    # bellman operator
    iter_ev = ev -> cal_ev(u, ev, mp, mi)

    # fixed point of expected value
    ev = fix_point(iter_ev, ic.ev_init[:, cnsm_type], err_tol=1e-12, max_iter=1000)                          
    return ev
end


function cal_ev(util::AbstractMatrix, ev::AbstractVector,
                mp::ModelParameter, mi::ModelIndex)
    
    # decision value
    (; v) = cal_deci_val(util, ev, mp, mi)

    # expected value of each state
    ev_new = logsum.(eachrow(coalesce.(v, -Inf)), mp.sigma)
    return ev_new
end


function fix_point(f::Function, ev::AbstractVector; err_tol=1e-8, max_iter=1000)
    
    #
    for i in 1:max_iter
        ev_new = f(ev)
        if maximum(abs.(ev_new .- ev)) < err_tol
            return ev_new
        end
        ev = ev_new
    end

    error("no convergence after $max_iter iterations")
end


function cal_tra(ccp::AbstractMatrix, mi::ModelIndex)
    
    # 
    tra_trd = ccp[:, vcat(mi.deci_trd, mi.purge_index)[mi.col_noacc]]
    tra_keep =  Diagonal(ccp[:, mi.keep_index])
    tra_all = tra_trd .+ tra_keep

    return (; tra_trd, tra_keep, tra_all)
end


function cal_deci_val(util::AbstractMatrix, ev::AbstractVector,
                       mp::ModelParameter, mi::ModelIndex)
    
    v = Matrix{Union{eltype(util), Missing}}(undef, mi.num_state, mi.num_decision)

    # calculate accident probability
    (; aging_mat, acc_prob) = cal_aging_mat(mp, mi)

    # calculate expected value for owning a car in the next period
    ev_car_next = (1 .- acc_prob) .* ev[mi.sta_owncar] .+ acc_prob .* ev[mi.sta_case_scrp]

    ## decision: keep
    v[mi.excluk_index, mi.keep_index] .= util[mi.excluk_index, mi.keep_index] .+ 
                                         mp.beta .* ev_car_next[mi.excluk_index .+ 1]
    v[mi.cluk_index, mi.keep_index] .= missing
    v[mi.nocar_index, mi.keep_index] = missing

    ## decision: trade
    v[:, mi.deci_trd] .= util[:, mi.deci_trd] .+ mp.beta .* ev_car_next'

    ## decision: purge
    v[:, mi.purge_index] = util[:, mi.purge_index] .+ mp.beta * ev[mi.nocar_index]

    return (; v, aging_mat)
end


function cal_aging_mat(mp::ModelParameter, mi::ModelIndex)

    ### accident probability 
    acc_prob = cal_acc_prob.(mi.pstrd_index[mi.sta_owncar, :type], 
                             mi.pstrd_index[mi.sta_owncar, :age],
                             Ref(mp), Ref(mi))::Vector{Float64}

    # index for car with age equals to age bar minus 1
    i = subset(groupby(mi.pstrd_index, :type), 
                       :age => x -> (x.>=0) .& (x.==maximum(x))
                       ).pstrd_index
    acc_prob[i] .= 1.0

    # generate matrix
    aging_mat = (mi.Q_noacc .+ mi.dQ .* vcat(acc_prob, 1)[mi.col_noacc])::SparseMatrixCSC{Float64, Int64}
    aging_mat_trd = (mi.F_noacc + mi.dF .* vcat(acc_prob, 1))::SparseMatrixCSC{Float64, Int64}
    return (; aging_mat, aging_mat_trd, acc_prob)
end


function cal_acc_prob(car_type::Int, car_age::Int, mp::ModelParameter, mi::ModelIndex)
    
    # inspection year dummy
    inspection = iseven(car_age) && car_age >= 4

    # calculate accident probability for particular car type and car age (scalar)
    acc_val = mp.acc_0[car_type] + mp.acc_age[car_type] * car_age + mp.acc_even[car_type] * inspection
    acc_prob = 1 / (1 + exp(-acc_val))
    return acc_prob
end


end