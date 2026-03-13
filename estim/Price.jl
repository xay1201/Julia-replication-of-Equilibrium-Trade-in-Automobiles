module Price

using DataFrames
using ModelParameters

function cal_prices_sell(prices_endo::AbstractVector, mp::ModelParameter, mi::ModelIndex)
    #=

        Output: A vector with shape of num_state(101)
    =#
    # Intialize space
    prices_sell = Vector{Union{eltype(prices_endo), eltype(mp.trdcst_sell), Missing}}(undef, mi.num_state)

    # age vector and event vector
    ages = mi.state_index.age
    event = (iseven.(mi.state_index.age)) .& (mi.state_index.age .>= 4)

    # selling price for non-clunker car
    for (j, i) in enumerate(mi.excluk_index)
        prices_sell[i] = (1 - mp.trdcst_sell_per) * prices_endo[j] - mp.trdcst_sell -
                         mp.trdcst_sell_age * ages[i] - mp.trdcst_sell_evt * event[i]
    end

    # selling price price for clunker car
    prices_sell[mi.cluk_index] .= mp.price_scrap

    # selling price for no car
    prices_sell[mi.nocar_index] = missing

    return prices_sell
end


function cal_prices_buy(prices_endo::AbstractVector, mp::ModelParameter, mi::ModelIndex)

    # Initialize space
    prices_buy = Vector{Union{eltype(prices_endo), Missing}}(undef, mi.num_decision)
    
    # buying price for used car
    prices_buy[mi.usedcar_index] = mp.trdcst_buy .+ (1 + mp.trdcst_buy_per) .* prices_endo

    # buying price for new car
    prices_buy[mi.newcar_index] .= mp.trdcst_buy .+ (1 + mp.trdcst_buy_per) .* mp.price_newcar

    # buying price for purge
    prices_buy[mi.keep_index] = missing
    prices_buy[mi.purge_index] = missing

    return prices_buy
end




end