module Utility

using DataFrames
using ModelParameters, Price, LogitModel

export cal_curr_util

function cal_car_util(cnsm_type::Int, car_type::Int, car_age::Int, mp::ModelParameter)
    # if inspection year dummy
    inspection = car_age >=4 && iseven(car_age)

    # utility of car
    # u = u0 + u_age × age + u_age_sq × age^2 + insp × u_even
    util = mp.u0[cnsm_type, car_type] + mp.u_age[cnsm_type, car_type] * car_age + 
           mp.u_age_sq[cnsm_type, car_type] * car_age^2 + 
           inspection * mp.u_even[cnsm_type, car_type]
    return util
end


function cal_curr_util(prices_endo::AbstractVector, cnsm_type::Int, mp::ModelParameter, mi::ModelIndex)
    
    #=
    cal_curr_util:
        Calculate utility of ... ignoring expected state value in next period.

    Input:

    Output:
        u: Matrix with shape of [num_state, num_decision]   
        optn_val_scrap: option value of scrap 
        cond_choi_prob_scrap: conditioanl choice probability of scrap rather than sell given state.
    =#
    
    # price of selling car
    psell = Price.cal_prices_sell(prices_endo, mp, mi) 

    # price of buying car
    pbuy = Price.cal_prices_buy(prices_endo, mp, mi)

    # price of scrap for every type-age car
    pscrap = vcat([fill(mp.price_scrap[i], mp.car_agebar[i]) for i in 1:mp.num_car_type]..., missing)
    
    # option value from scrap
    # conditional choice probability of scrap rather than selling
    (; opval_scrap, ccp_scrap) = LogitModel.cal_cond_choi_prob_scrap(psell, pscrap, cnsm_type, mp, mi)

    #================= Fill the state-decision value matrix ================#
    u = Matrix{Union{eltype(psell), Missing}}(undef, mi.num_state, mi.num_decision)

    #=== decision: keep ===#
    ## state: no clunker car => decision: keep
    u[mi.excluk_index, mi.keep_index] = cal_car_util.(cnsm_type, mi.state_index[mi.excluk_index, :type], 
                                                      mi.state_index[mi.excluk_index, :age], Ref(mp)) 
    
    ## state: clunker car => decision: keep
    u[mi.cluk_index, mi.keep_index] .= missing

    ## state: nocar => decision: keep
    u[mi.nocar_index, mi.keep_index] = missing
    

    #=== decision: trade ===#

    ## state: own car => decision: trade(both used car and new car)
    # utility of target car
    util_trade = cal_car_util.(cnsm_type, mi.decision_index[mi.deci_trd, :type], mi.decision_index[mi.deci_trd, :age], Ref(mp))
    
    # fill matrix
    u[mi.sta_owncar, mi.deci_trd] = util_trade' .+ opval_scrap[mi.sta_owncar] .+ 
                                    mp.μ[cnsm_type] .* (psell[mi.sta_owncar] .- pbuy[mi.deci_trd]') .- 
                                    mp.trdcst_psy[cnsm_type]

    ##  state: no car => decision: trade
    u[mi.nocar_index, mi.deci_trd] = util_trade' .- mp.μ[cnsm_type] .* pbuy[mi.deci_trd]' .- 
                                     mp.trdcst_psy[cnsm_type] .- mp.trdcst_psynocar[cnsm_type] .-
                                     mp.trdcst_nocarsc[cnsm_type]


    #=== decision: purge ===#
    ## state: own car => decision: purge
    u[mi.sta_owncar, mi.purge_index] = mp.u_nocar[cnsm_type] .+ opval_scrap[mi.sta_owncar] .+ 
                                       mp.μ[cnsm_type] .* psell[mi.sta_owncar]

    ## state: no car => deicisoin: purge
    u[mi.nocar_index, mi.purge_index] = mp.u_nocar[cnsm_type]
    
    return (; u, opval_scrap, ccp_scrap)
end


end