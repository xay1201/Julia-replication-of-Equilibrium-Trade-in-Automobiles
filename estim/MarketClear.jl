module MarketClear
    
using DataFrames, LinearAlgebra, QuantEcon, NLsolve, ForwardDiff, NonlinearSolve
using ModelParameters, Bellman, Utility, LogitModel, Derivative


function cal_eq_Π(price_eq::AbstractVector, cnsm_type::Int,
                  mp::ModelParameter, mi::ModelIndex)

    #
    ic = Bellman.InitialCondition()

    # calculate utility
    (; u, opval_scrap, ccp_scrap) = Utility.cal_curr_util(price_eq, cnsm_type, mp, mi)

    # update initial expected value in struct
    ev = Bellman.cal_ev(Val(:NLsl), u, cnsm_type, ic, mp, mi)

    # conditional choice probability 
    ccp = LogitModel.cal_cond_choi_prob(u, ev, mp, mi)


    return (; ccp, ccp_scrap)
end


function solve_price(ic::InitialCondition, mp::ModelParameter, mi::ModelIndex)
    
    # objective function
    f! = (F, u, p) -> begin
        (; ic, mp, mi) = p
        ed = cal_ed(u, ic, mp, mi)

        F .= ed
    end
    # gradient matrix
    j! = (J, u, p) -> begin
        (; ic, mp, mi) = p
        ∂ed = cal_∂ed(u, ic, mp, mi)

        J .= ∂ed
    end

    # problem set up
    nlf = NonlinearFunction(f!; jac=j!)
    p = (; ic, mp, mi)
    nlp = NonlinearProblem(nlf, mp.price_init, p)
    
    # solve equation
    sol = NonlinearSolve.solve(nlp, TrustRegion(),
            abstol = 1e-6,    
            reltol = 1e-6,    
            maxiters = 50, 
            # show_trace = Val(true),  
            # trace_level = TraceMinimal(), 
            ) 

    # update
    mp.price_init = sol.u

    return sol
end


function solve_price(method::Symbol, mp::ModelParameter, mi::ModelIndex)
    
    ic = Bellman.InitialCondition()

    #
    f! = (F, p) -> begin
        ed = cal_ed(p, ic, mp, mi)   
        F .= ed
    end

    #
    j! = (J, p) -> begin
        ∂ed = cal_∂ed(p, ic, mp, mi)
        
        J .= ∂ed
    end

    #
    fj! = (F, J, p) -> begin
        (; ed, ∂ed) = cal_ed_∂ed(p, ic, mp, mi)    

        F .= ed
        J .= ∂ed
    end

    #
    F_dummy = similar(mp.price_init)
    N = length(mp.price_init)
    J_dummy = Matrix{eltype(mp.price_init)}(undef, N, N)
    df = OnceDifferentiable(f!, j!, fj!, mp.price_init, F_dummy, J_dummy)

    # 
    res = nlsolve(df, mp.price_init, method = method,  
                 iterations = 1000,      
                 show_trace = true,      
                 ftol = 1e-10)
    return res

end


function cal_ed(price_init::AbstractVector, ic::InitialCondition, 
                mp::ModelParameter, mi::ModelIndex)
    #
    N = mi.num_endoprice
    ed = zeros(eltype(price_init), N)

    # 
    for i in 1:mp.num_cnsm_type
        # 
        ed_cm = cal_ed(price_init, i, ic, mp, mi)
        
        # 
        weight = mp.share_cnsm_type[i]
        
        # 
        ed .+= ed_cm .* weight
    end
    return ed
end


function cal_ed(price_init::AbstractVector, cnsm_type::Int, ic::InitialCondition, 
                    mp::ModelParameter, mi::ModelIndex)
    
    # aging matrix
    (; aging_mat, aging_mat_trd) = Bellman.cal_aging_mat(mp, mi)

    # calculate utility
    (; u, opval_scrap, ccp_scrap) = Utility.cal_curr_util(price_init, cnsm_type, mp, mi)

    # update initial expected value in struct
    ev = Bellman.cal_ev(Val(:NLsl), u, cnsm_type, ic, mp, mi)
    ic.ev_init[:, cnsm_type] .= ev

    # conditional choice probability 
    ccp = LogitModel.cal_cond_choi_prob(u, ev, mp, mi)

    # trade transition matrix and aging transition matrix
    (; tra_trd, tra_keep, tra_all) = Bellman.cal_tra(ccp, mi)

    # conditional transition probability
    # car distribution
    (; ctp, q) = Bellman.cal_ctp(tra_all, aging_mat, mi)

    # excessive demand equals to demand minus supply
    ed_cm = tra_trd[:, mi.excluk_index]' * q .- (1 .- ccp[mi.excluk_index, mi.keep_index]) .*
            (1 .- ccp_scrap[mi.excluk_index]) .* q[mi.excluk_index]
    return ed_cm
end


function cal_∂ed(price_init::AbstractVector, ic::InitialCondition, 
                 mp::ModelParameter, mi::ModelIndex)
    #
    N = mi.num_endoprice
    ∂ed = zeros(eltype(price_init), N, N)

    # 
    for i in 1:mp.num_cnsm_type
        # 
        ∂ed_cm = cal_∂ed(price_init, i, ic, mp, mi)
        
        # 
        weight = mp.share_cnsm_type[i]
        
        # 
        ∂ed .+= ∂ed_cm .* weight
    end
    return ∂ed
end


function cal_∂ed(price_init::AbstractVector, cnsm_type::Int, ic::InitialCondition, 
                 mp::ModelParameter, mi::ModelIndex)
    
    # aging matrix
    (; aging_mat, aging_mat_trd) = Bellman.cal_aging_mat(mp, mi)

    # calculate utility
    (; u, opval_scrap, ccp_scrap) = Utility.cal_curr_util(price_init, cnsm_type, mp, mi)

    # update initial expected value in struct
    ev = Bellman.cal_ev(Val(:NLsl), u, cnsm_type, ic, mp, mi)
    ic.ev_init[:, cnsm_type] .= ev

    # conditional choice probability 
    ccp = LogitModel.cal_cond_choi_prob(u, ev, mp, mi)

    # trade transition matrix and aging transition matrix
    (; tra_trd, tra_keep, tra_all) = Bellman.cal_tra(ccp, mi)

    # conditional transition probability
    # car distribution
    (; ctp, q) = Bellman.cal_ctp(tra_all, aging_mat, mi)
    
    # Jacobian Matrix
    J = Derivative.cal_all_∂p(ccp, ccp_scrap, ctp, aging_mat, aging_mat_trd, cnsm_type, mp, mi)
    ∂ed_cm = J.∂ed∂p

    return ∂ed_cm
end


function cal_ed_∂ed(price_init::AbstractVector, ic::InitialCondition, 
                 mp::ModelParameter, mi::ModelIndex)

    #
    N = mi.num_endoprice
    ed = zeros(eltype(price_init), N)
    ∂ed = zeros(eltype(price_init), N, N)

    # 
    for i in 1:mp.num_cnsm_type
        # 
        res = cal_ed_∂ed(price_init, i, ic, mp, mi)
        
        # 
        weight = mp.share_cnsm_type[i]
        
        # 
        ed .+= res.ed_cm .* weight
        ∂ed .+= res.∂ed_cm .* weight
    end
    return (; ed, ∂ed)
end


function cal_ed_∂ed(price_init::AbstractVector, cnsm_type::Int, ic::InitialCondition, 
                    mp::ModelParameter, mi::ModelIndex)
    
    # aging matrix
    (; aging_mat, aging_mat_trd) = Bellman.cal_aging_mat(mp, mi)

    # calculate utility
    (; u, opval_scrap, ccp_scrap) = Utility.cal_curr_util(price_init, cnsm_type, mp, mi)

    # update initial expected value in struct
    ev = Bellman.cal_ev(Val(:NLsl), u, cnsm_type, ic, mp, mi)
    ic.ev_init[:, cnsm_type] .= ev

    # conditional choice probability 
    ccp = LogitModel.cal_cond_choi_prob(u, ev, mp, mi)

    # trade transition matrix and aging transition matrix
    (; tra_trd, tra_keep, tra_all) = Bellman.cal_tra(ccp, mi)

    # conditional transition probability
    # car distribution
    (; ctp, q) = Bellman.cal_ctp(tra_all, aging_mat, mi)
    
    # ed
    ed_cm = tra_trd[:, mi.excluk_index]' * q .- (1 .- ccp[mi.excluk_index, mi.keep_index]) .*
            (1 .- ccp_scrap[mi.excluk_index]) .* q[mi.excluk_index]

    # Jacobian Matrix
    J = Derivative.cal_all_∂p(ccp, ccp_scrap, ctp, aging_mat, aging_mat_trd, cnsm_type, mp, mi)
    ∂ed_cm = J.∂ed∂p

    return (; ed_cm, ∂ed_cm)
end


# function solve_price(mp::ModelParameter, mi::ModelIndex)
    
#     #
#     ic = Bellman.InitialCondition()
#     wrapper_f! = (F, p) -> begin
#         ed = cal_ed(p, ic, mp, mi)   
#         F .= ed
#     end
    
#     #
#     res = nlsolve(wrapper_f!, mp.price_init, show_trace=true, autodiff=:forward, ftol=1e-8)
#     return res
# end


# function cal_ed(price_init::AbstractVector, ic::InitialCondition, 
#                 mp::ModelParameter, mi::ModelIndex)
#     #
#     ed_cm = mapreduce((x -> cal_ed(price_init, x, ic, mp, mi)),
#                             hcat, 1:mp.num_cnsm_type)
#     ed = ed_cm * mp.share_cnsm_type

#     return ed
# end


# function cal_ed(price_init::AbstractVector, cnsm_type::Int, ic::InitialCondition, 
#                         mp::ModelParameter, mi::ModelIndex)
    
#     # aging matrix
#     (; aging_mat) = Bellman.cal_aging_mat(mp, mi)

#     # calculate utility
#     (; u, opval_scrap, ccp_scrap) = Utility.cal_curr_util(price_init, cnsm_type, mp, mi)

#     # update initial expected value in struct
#     ev = Bellman.cal_ev(u, cnsm_type, ic, mp, mi)
#     ic.ev_init[:, cnsm_type] .= ForwardDiff.value.(ev);

#     # conditional choice probability 
#     ccp = LogitModel.cal_cond_choi_prob(u, ev, mp, mi)

#     # trade transition matrix and aging transition matrix
#     (; tra_trd, tra_keep, tra_all) = Bellman.cal_tra(ccp, mi)

#     # conditional transition probability
#     # car distribution
#     (; ctp, q) = Bellman.cal_ctp(tra_all, aging_mat, mi)

#     # excessive demand equals to demand minus supply
#     ed_cm = tra_trd[:, mi.excluk_index]' * q .- (1 .- ccp[mi.excluk_index, mi.keep_index]) .*
#             (1 .- ccp_scrap[mi.excluk_index]) .* q[mi.excluk_index]

#     return ed_cm
# end


end