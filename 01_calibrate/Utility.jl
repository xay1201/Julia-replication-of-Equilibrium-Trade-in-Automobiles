module Utility

using DataFrames
using ModelParameters, Price, LogitModel

export cal_curr_util

"""
Calculates the baseline utility of possessing a specific car type and age for a given consumer type.

Parameters:
- `cnsm_type`: Integer representing the consumer type index.
- `car_type`: Integer representing the car type index.
- `car_age`: Integer representing the current age of the car.
- `mp`: The ModelParameter struct.

Returns:
- `util`: A scalar representing the calculated utility.
"""
function cal_car_util(cnsm_type::Int, car_type::Int, car_age::Int, mp::ModelParameter)
    
    # Determine if the current car age requires a mandatory inspection
    inspection = car_age >=4 && iseven(car_age)

    # Calculate total utility by aggregating base utility, age depreciation, and inspection penalties
    util = mp.u0[cnsm_type, car_type] + mp.u_age[cnsm_type, car_type] * car_age + 
           mp.u_age_sq[cnsm_type, car_type] * car_age^2 + 
           inspection * mp.u_even[cnsm_type, car_type]
           
    return util
end

"""
Calculates the current period utility matrix and scrapping option values for a specific consumer type.

Parameters:
- `prices_endo`: Vector of endogenous used car prices.
- `cnsm_type`: Integer representing the consumer type index.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.

Returns:
- A NamedTuple containing:
  - `u`: Matrix of utilities mapping states to decisions.
  - `opval_scrap`: Vector representing the optional value of scrapping.
  - `ccp_scrap`: Vector representing conditional choice probabilities of scrapping.
"""
function cal_curr_util(prices_endo::AbstractVector, cnsm_type::Int, mp::ModelParameter, mi::ModelIndex)
    
    # Derive the net selling prices for the entire state space
    psell = Price.cal_prices_sell(prices_endo, mp, mi) 

    # Derive the gross purchasing prices for the entire decision space
    pbuy = Price.cal_prices_buy(prices_endo, mp, mi)

    # Construct a continuous vector of baseline scrap prices matching car capacities
    pscrap = vcat([fill(mp.price_scrap[i], mp.car_agebar[i]) for i in 1:mp.num_car_type]..., missing)
    
    # Calculate the optional values and conditional probabilities for the scrap nesting
    (; opval_scrap, ccp_scrap) = LogitModel.cal_cond_choi_prob_scrap(psell, pscrap, cnsm_type, mp, mi)

    # Initialize the utility matrix bridging the state and decision dimensions
    u = Matrix{Union{eltype(psell), Missing}}(undef, mi.num_state, mi.num_decision)

    # Evaluate the utility of the 'keep' decision for valid non-clunker cars
    u[mi.excluk_index, mi.keep_index] = cal_car_util.(cnsm_type, mi.state_index[mi.excluk_index, :type], 
                                                      mi.state_index[mi.excluk_index, :age], Ref(mp)) 
    
    # Restrict the 'keep' decision for clunker cars by assigning missing utility
    u[mi.cluk_index, mi.keep_index] .= missing

    # Restrict the 'keep' decision for the no-car state by assigning missing utility
    u[mi.nocar_index, mi.keep_index] = missing
    
    # Calculate baseline utilities for the targeted acquisition options
    util_trade = cal_car_util.(cnsm_type, mi.decision_index[mi.deci_trd, :type], mi.decision_index[mi.deci_trd, :age], Ref(mp))
    
    # Populate utilities for 'trade' decisions originating from an owned car state
    u[mi.sta_owncar, mi.deci_trd] = util_trade' .+ opval_scrap[mi.sta_owncar] .+ 
                                    mp.μ[cnsm_type] .* (psell[mi.sta_owncar] .- pbuy[mi.deci_trd]') .- 
                                    mp.trdcst_psy[cnsm_type]

    # Populate utilities for 'trade' decisions originating from the no-car state
    u[mi.nocar_index, mi.deci_trd] = util_trade' .- mp.μ[cnsm_type] .* pbuy[mi.deci_trd]' .- 
                                     mp.trdcst_psy[cnsm_type] .- mp.trdcst_psynocar[cnsm_type] .-
                                     mp.trdcst_nocarsc[cnsm_type]

    # Evaluate the utility of the 'purge' decision originating from an owned car state
    u[mi.sta_owncar, mi.purge_index] = mp.u_nocar[cnsm_type] .+ opval_scrap[mi.sta_owncar] .+ 
                                       mp.μ[cnsm_type] .* psell[mi.sta_owncar]

    # Evaluate the utility of the 'purge' decision originating from the no-car state
    u[mi.nocar_index, mi.purge_index] = mp.u_nocar[cnsm_type]
    
    return (; u, opval_scrap, ccp_scrap)
end

end