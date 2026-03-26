module Welfare

using DataFrames
using ModelParameters, UpdateParams, MarketClear, Bellman, Utility, LogitModel

export WelfareParams

"""
Stores the parameters used to calculate aggregate welfare, externalities, and social costs.
All monetary values are measured in 1000 DKK unless otherwise specified.

Fields:
- `social_cost_co2`: The standard social cost of carbon emissions.
- `social_cost_co2_high`: The high-scenario social cost of carbon emissions.
- `gas_share`: The proportion of gasoline vehicles in the fleet.
- `extern_cost_km`: The monetized externality cost per kilometer driven.
- `co2_per_liter`: The physical constant for CO2 emissions per liter of fuel consumed.
"""
Base.@kwdef mutable struct WelfareParams
    social_cost_co2::Float64      = 50.0 * 5.8 / 1000.0
    social_cost_co2_high::Float64 = 250.0 * 5.8 / 1000.0

    gas_share::Float64            = 0.80
    extern_cost_km::Float64       = 0.0478 + 0.2095 + 0.3368 + 0.0097 + 
                                    0.011083 * 0.80 + 0.044565 * (1.0 - 0.80)

    co2_per_liter::Float64        = 2.392
end

"""
Stores the aggregated macroeconomic outcomes and welfare metrics.

Fields:
- `consumer_surplus`: The total consumer surplus across all types.
- `consumer_surplus_tau`: A vector of consumer surplus values for each consumer type.
- `revenue_car`: The total government revenue collected from car registration taxes.
- `revenue_fuel`: The total government revenue collected from fuel taxes.
- `total_revenue`: The sum of all government tax revenues.
- `total_vkt`: The total vehicle kilometers traveled.
- `total_fuel`: The total fuel consumption.
- `total_co2`: The total CO2 emissions.
- `extern_vkt`: The total monetized externalities from driving.
- `extern_co2`: The total monetized externalities from CO2 emissions.
- `total_extern`: The sum of all driving and emission externalities.
- `social_surplus_total`: The baseline calculation of total social surplus.
- `social_surplus_ex_co2`: The total social surplus excluding CO2 externalities.
- `social_surplus_total_highco2`: The total social surplus evaluating CO2 externalities at a higher cost.
"""
Base.@kwdef mutable struct WelfareOutcomes
    consumer_surplus::Float64 = .0
    consumer_surplus_tau::Vector{Float64} = [.0]
    
    revenue_car::Float64 = .0
    revenue_fuel::Float64 = .0
    total_revenue::Float64 = .0
    
    total_vkt::Float64 = .0
    total_fuel::Float64 = .0
    total_co2::Float64 = .0
    
    extern_vkt::Float64 = .0
    extern_co2::Float64 = .0
    total_extern::Float64 = .0
    
    social_surplus_total::Float64 = .0
    
    social_surplus_ex_co2::Float64 = .0
    social_surplus_total_highco2::Float64 = .0
end

# ==============================================================================
# 1. Consumer Surplus Calculation
# ==============================================================================

"""
Calculates the annualized expected consumer surplus.

Parameters:
- `mp`: The ModelParameter struct.
- `ev_mat`: The expected value function matrix.
- `q_mat`: The steady-state pre-trade distribution matrix.

Returns:
- `cs_total`: The total consumer surplus aggregated across the population.
- `cs_tau`: A vector containing the consumer surplus for each consumer type.
"""
function calc_consumer_surplus(mp::ModelParameter, ev_mat::Matrix{Float64}, q_mat::Matrix{Float64})
    
    # Initialize the array for consumer surplus
    num_tau = mp.num_cnsm_type
    cs_tau = zeros(Float64, num_tau)
    
    for tau in 1:num_tau
        # Calculate expected utility using the dot product of the value function and steady state probability
        expected_utility = sum(ev_mat[:, tau] .* q_mat[:, tau])
        
        # Convert expected utility to monetary value using the marginal utility of money
        monetary_value = expected_utility / mp.μ[tau]
        
        # Annualize the monetary surplus using the discount factor
        cs_tau[tau] = (1.0 - mp.beta) * monetary_value
    end
    
    # Aggregate the total surplus using the population shares of each consumer type
    cs_total = sum(cs_tau .* mp.share_cnsm_type)
    
    return cs_total, cs_tau
end

# ==============================================================================
# 2. Driving, Fuel, and Emissions Calculation
# ==============================================================================

"""
Calculates the total Vehicle Kilometers Traveled (VKT), fuel consumption, and CO2 emissions.

Parameters:
- `mp`: The ModelParameter struct.
- `up`: The UtilityParameter struct.
- `wp`: The WelfareParams struct.
- `mi`: The ModelIndex struct.
- `h_mat`: The steady-state post-trade distribution matrix.

Returns:
- `total_vkt`: Aggregate vehicle kilometers traveled.
- `total_fuel`: Aggregate fuel consumption.
- `total_co2`: Aggregate CO2 emissions.
- `fuel_mat`: Matrix containing fuel consumption per state per consumer type.
"""
function calc_driving_and_emissions(mp::ModelParameter, up::UtilityParameter, wp::WelfareParams, 
                                    mi::ModelIndex, h_mat::Matrix{Float64})
    
    total_vkt = 0.0
    total_fuel = 0.0
    total_co2 = 0.0
    
    # Initialize the matrix to store fuel consumption per state per consumer type
    fuel_mat = zeros(Float64, mi.num_pstrd, mp.num_cnsm_type)
    
    for is in 1:mi.num_pstrd
        car_type = mi.pstrd_index.type[is]
        age = mi.pstrd_index.age[is]
        
        # Skip calculations for the no-car state as driving is zero
        if car_type <= 0
            continue
        end
        
        # Calculate the real fuel cost per kilometer
        pkm = (mp.price_fuel / mp.fuel_effcy[car_type]) * 1000.0
        
        for tau in 1:mp.num_cnsm_type
            # Calculate optimal driving behavior based on structural parameters
            net_util = up.γ0[tau, car_type] + up.γ1[tau] * age - mp.μ[tau] * pkm
            
            # Derive optimal kilometers and corresponding fuel/emissions (phi is negative)
            vkt = max(0.0, -net_util / up.ϕ[tau])
            fuel = vkt / mp.fuel_effcy[car_type]
            co2 = fuel * wp.co2_per_liter
            
            fuel_mat[is, tau] = fuel
            
            # Aggregate totals weighted by the population share and state probability
            weight = mp.share_cnsm_type[tau] * h_mat[is, tau]
            total_vkt  += vkt * weight
            total_fuel += fuel * weight
            total_co2  += co2 * weight
        end
    end
    
    return total_vkt, total_fuel, total_co2, fuel_mat
end

# ==============================================================================
# 3. Government Revenue Calculation
# ==============================================================================

"""
Calculates the government revenue collected from car registration taxes and fuel taxes.

Parameters:
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.
- `h_mat`: The steady-state post-trade distribution matrix.
- `fuel_mat`: The fuel consumption matrix.

Returns:
- `revenue_car`: Total revenue from car registration taxes.
- `revenue_fuel`: Total revenue from fuel taxes.
- `total_revenue`: The sum of all collected tax revenues.
"""
function calc_government_revenue(mp::ModelParameter, mi::ModelIndex, 
                                 h_mat::Matrix{Float64}, fuel_mat::Matrix{Float64})
    
    revenue_car = 0.0
    revenue_fuel = 0.0
    
    # Calculate Registration Tax Revenue from new cars only
    for j in 1:mp.num_car_type
        # Determine the tax paid per new car
        tax_per_car = mp.price_newcar[j] - mp.price_newcar_notax[j]
        
        # Extract the index of the new car in the post-trade state space
        idx_newcar = mi.pst_newcar[j]
        
        for tau in 1:mp.num_cnsm_type
            weight = mp.share_cnsm_type[tau] * h_mat[idx_newcar, tau]
            revenue_car += tax_per_car * weight
        end
    end
    
    # Calculate Fuel Tax Revenue
    fuel_tax_per_1000L = (mp.price_fuel - mp.price_fuel_notax) * 1000.0
    
    for tau in 1:mp.num_cnsm_type
        for is in 1:mi.num_pstrd
            weight = mp.share_cnsm_type[tau] * h_mat[is, tau]
            revenue_fuel += fuel_mat[is, tau] * fuel_tax_per_1000L * weight
        end
    end
    
    # Sum registration and fuel tax revenues
    total_revenue = revenue_car + revenue_fuel
    
    return revenue_car, revenue_fuel, total_revenue
end

# ==============================================================================
# 4. Master Function: Total Social Welfare
# ==============================================================================

"""
Calculates the ultimate social welfare metrics by aggregating surplus, externalities, and revenue.

Parameters:
- `mp`: The ModelParameter struct.
- `up`: The UtilityParameter struct.
- `wp`: The WelfareParams struct.
- `mi`: The ModelIndex struct.
- `ev_mat`: The expected value matrix.
- `q_mat`: The pre-trade distribution matrix.
- `h_mat`: The post-trade distribution matrix.

Returns:
- `out`: A WelfareOutcomes struct containing all calculated macroeconomic metrics.
"""
function calc_total_welfare(mp::ModelParameter, up::UtilityParameter, wp::WelfareParams, 
                            mi::ModelIndex, ev_mat::Matrix{Float64}, 
                            q_mat::Matrix{Float64}, h_mat::Matrix{Float64})
                            
    out = WelfareOutcomes()
    
    # Calculate Consumer Surplus
    out.consumer_surplus, out.consumer_surplus_tau = calc_consumer_surplus(mp, ev_mat, q_mat)
    
    # Calculate Physical Outcomes (Driving and Emissions)
    out.total_vkt, out.total_fuel, out.total_co2, fuel_mat = 
        calc_driving_and_emissions(mp, up, wp, mi, h_mat)
        
    # Monetize Externalities based on calculated physical outcomes
    out.extern_co2 = out.total_co2 * wp.social_cost_co2
    out.extern_vkt = out.total_vkt * wp.extern_cost_km
    out.total_extern = out.extern_co2 + out.extern_vkt
    
    # Calculate Government Revenue from cars and fuels
    out.revenue_car, out.revenue_fuel, out.total_revenue = 
        calc_government_revenue(mp, mi, h_mat, fuel_mat)
        
    # Calculate the standard total social surplus
    out.social_surplus_total = out.consumer_surplus + out.total_revenue - out.total_extern
    
    # Calculate the total social surplus excluding CO2 externalities
    out.social_surplus_ex_co2 = out.consumer_surplus + out.total_revenue - out.extern_vkt
    
    # Calculate the total social surplus evaluating CO2 externalities at a higher cost scenario
    out.social_surplus_total_highco2 = out.consumer_surplus + out.total_revenue - out.extern_vkt - (out.total_co2 * wp.social_cost_co2_high)
    
    return out
    return out
end

# ==============================================================================
# 5. Master Evaluator (General Equilibrium)
# ==============================================================================

"""
Evaluates counterfactual welfare by solving for a new general equilibrium.

Parameters:
- `mp_cf`: The ModelParameter struct containing counterfactual definitions.
- `mi`: The ModelIndex struct.
- `up`: The UtilityParameter struct.
- `wp`: The WelfareParams struct.
- `ic`: The InitialCondition struct.

Returns:
- A NamedTuple containing the updated outcomes, parameters, and solver solution.
"""
function cal_welfare(mp_cf::ModelParameter, 
                     mi::ModelIndex,
                     up::UtilityParameter, 
                     wp::WelfareParams,
                     ic::Bellman.InitialCondition)
    
    # Solve for general equilibrium and update the initial prices inside mp_cf
    sol = MarketClear.solve_price(ic, mp_cf, mi)
    
    # Initialize matrices to reconstruct state distributions
    ev_mat = zeros(Float64, mi.num_state, mp_cf.num_cnsm_type)
    q_mat  = zeros(Float64, mi.num_state, mp_cf.num_cnsm_type)
    h_mat  = zeros(Float64, mi.num_pstrd, mp_cf.num_cnsm_type)
    
    (; aging_mat) = Bellman.cal_aging_mat(mp_cf, mi)

    # Compute utilities, values, and distributions for each consumer type
    for tau in 1:mp_cf.num_cnsm_type
        (; u) = Utility.cal_curr_util(mp_cf.price_init, tau, mp_cf, mi)
        ev = Bellman.cal_ev(Val(:NLsl), u, tau, ic, mp_cf, mi)
        ic.ev_init[:, tau] .= ev  
        ev_mat[:, tau] = ev
        
        ccp = LogitModel.cal_cond_choi_prob(u, ev, mp_cf, mi)
        (; tra_all) = Bellman.cal_tra(ccp, mi)
        
        (; q) = Bellman.cal_ctp(tra_all, aging_mat, mi)
        q_mat[:, tau] = q
        h_mat[:, tau] = tra_all' * q
    end
    
    # Compute and return all aggregated welfare metrics
    outcomes = calc_total_welfare(mp_cf, up, wp, mi, ev_mat, q_mat, h_mat)
    return (; outcomes, mp_cf, sol)
end

# ==============================================================================
# 5.5 Master Evaluator (Naive / Fixed Price)
# ==============================================================================

"""
Evaluates counterfactual welfare using fixed prices, bypassing the general equilibrium solver.

Parameters:
- `::Val{:Fixed_price}`: Type matching parameter to trigger the fixed-price evaluation.
- `mp_cf_naive`: The ModelParameter struct containing scaled naive prices.
- `mi`: The ModelIndex struct.
- `up`: The UtilityParameter struct.
- `wp`: The WelfareParams struct.
- `ic`: The InitialCondition struct.

Returns:
- A NamedTuple containing the updated outcomes, parameters, and a null solver solution.
"""
function cal_welfare(::Val{:Fixed_price},
                     mp_cf_naive::ModelParameter, 
                     mi::ModelIndex,
                     up::UtilityParameter, 
                     wp::WelfareParams,
                     ic::Bellman.InitialCondition)
    
    # Initialize matrices to reconstruct state distributions using fixed naive prices
    ev_mat = zeros(Float64, mi.num_state, mp_cf_naive.num_cnsm_type)
    q_mat  = zeros(Float64, mi.num_state, mp_cf_naive.num_cnsm_type)
    h_mat  = zeros(Float64, mi.num_pstrd, mp_cf_naive.num_cnsm_type)
    
    (; aging_mat) = Bellman.cal_aging_mat(mp_cf_naive, mi)

    # Compute utilities, values, and distributions for each consumer type based on fixed prices
    for tau in 1:mp_cf_naive.num_cnsm_type
        (; u) = Utility.cal_curr_util(mp_cf_naive.price_init, tau, mp_cf_naive, mi)
        ev = Bellman.cal_ev(Val(:NLsl), u, tau, ic, mp_cf_naive, mi)
        ic.ev_init[:, tau] .= ev  
        ev_mat[:, tau] = ev
        
        ccp = LogitModel.cal_cond_choi_prob(u, ev, mp_cf_naive, mi)
        (; tra_all) = Bellman.cal_tra(ccp, mi)
        
        (; q) = Bellman.cal_ctp(tra_all, aging_mat, mi)
        q_mat[:, tau] = q
        h_mat[:, tau] = tra_all' * q
    end
    
    # Compute and return all aggregated welfare metrics
    outcomes = calc_total_welfare(mp_cf_naive, up, wp, mi, ev_mat, q_mat, h_mat)
    return (; outcomes, mp_cf=mp_cf_naive, sol=nothing)
end

end # module Welfare