module Price

using DataFrames
using ModelParameters

"""
Calculates the selling prices for all possible car states based on endogenous market prices and transaction costs.

Parameters:
- `prices_endo`: Vector of endogenous used car prices.
- `mp`: The ModelParameter struct containing trade cost parameters.
- `mi`: The ModelIndex struct containing state space indices.

Returns:
- `prices_sell`: Vector of net selling prices for each state.
"""
function cal_prices_sell(prices_endo::AbstractVector, mp::ModelParameter, mi::ModelIndex)
    
    # Initialize an array to store the net selling prices for each state
    prices_sell = Vector{Union{eltype(prices_endo), eltype(mp.trdcst_sell), Missing}}(undef, mi.num_state)

    # Extract car ages and create a boolean mask identifying mandatory inspection events
    ages = mi.state_index.age
    event = (iseven.(mi.state_index.age)) .& (mi.state_index.age .>= 4)

    # Calculate selling prices for standard cars by deducting proportional and fixed transaction costs
    for (j, i) in enumerate(mi.excluk_index)
        prices_sell[i] = (1 - mp.trdcst_sell_per) * prices_endo[j] - mp.trdcst_sell -
                         mp.trdcst_sell_age * ages[i] - mp.trdcst_sell_evt * event[i]
    end

    # Set the selling price for clunker cars to their exogenous scrap value
    prices_sell[mi.cluk_index] .= mp.price_scrap

    # Set the selling price for the no-car state to missing as it cannot be sold
    prices_sell[mi.nocar_index] = missing

    return prices_sell
end

"""
Calculates the purchasing prices for all possible vehicle trade decisions.

Parameters:
- `prices_endo`: Vector of endogenous used car prices.
- `mp`: The ModelParameter struct containing trade cost parameters.
- `mi`: The ModelIndex struct containing decision space indices.

Returns:
- `prices_buy`: Vector of gross buying prices for each decision.
"""
function cal_prices_buy(prices_endo::AbstractVector, mp::ModelParameter, mi::ModelIndex)

    # Initialize an array to store purchasing prices mapping to the decision space
    prices_buy = Vector{Union{eltype(prices_endo), Missing}}(undef, mi.num_decision)
    
    # Calculate gross buying prices for used cars by adding fixed and proportional transaction costs
    prices_buy[mi.usedcar_index] = mp.trdcst_buy .+ (1 + mp.trdcst_buy_per) .* prices_endo

    # Calculate gross buying prices for new cars using exogenous new car prices
    prices_buy[mi.newcar_index] .= mp.trdcst_buy .+ (1 + mp.trdcst_buy_per) .* mp.price_newcar

    # Set the buying price for keep and purge decisions to missing as they involve no acquisition
    prices_buy[mi.keep_index] = missing
    prices_buy[mi.purge_index] = missing

    return prices_buy
end

end