module FuelTaxNeur

using Roots
using ModelParameters, UpdateParams, Welfare, Bellman

export evaluate_baseline, find_revenue_neutral_tax

"""
Evaluates the baseline structural model to establish reference macroeconomic outcomes.

Parameters:
- `mp`: The baseline ModelParameter struct.
- `mi`: The ModelIndex struct mapping the state space.
- `up`: The UtilityParameter struct governing choices.
- `wp`: The WelfareParams struct defining external costs.
- `ic`: The InitialCondition struct for value iterations.

Returns:
- `res_base`: A NamedTuple encompassing the fully solved equilibrium baseline outcomes.
"""
function evaluate_baseline(mp::ModelParameter, mi::ModelIndex, up::UtilityParameter, 
                           wp::WelfareParams, ic::Bellman.InitialCondition)
                           
    # Trigger the core welfare evaluation routine
    println("\n[FuelTaxNeur] === Computing Baseline Equilibrium ===")
    res_base = Welfare.cal_welfare(mp, mi, up, wp, ic)
    
    # Output top-level baseline surplus and revenue parameters
    println("[FuelTaxNeur] Baseline Social Surplus: ", round(res_base.outcomes.social_surplus_total, digits=4))
    println("[FuelTaxNeur] Baseline Total Revenue:  ", round(res_base.outcomes.total_revenue, digits=4))
    
    return res_base
end

"""
Locates a revenue-neutral fuel tax multiplier by continuously solving for general equilibrium.

Parameters:
- `mp_target`: The counterfactual ModelParameter struct featuring modified background taxes.
- `mi`: The ModelIndex struct.
- `up`: The UtilityParameter struct.
- `wp`: The WelfareParams struct.
- `ic`: The InitialCondition struct.
- `target_revenue`: The target baseline revenue scalar to match.
- `search_range`: Tuple defining the root-finding boundaries for the fuel tax multiplier.

Returns:
- A NamedTuple comprising the optimal fuel tax, final equilibrium outcomes, counterfactual parameter set, and price solution array.
"""
function find_revenue_neutral_tax(mp_target::ModelParameter, mi::ModelIndex, up::UtilityParameter, 
                                  wp::WelfareParams, ic::Bellman.InitialCondition, target_revenue::Float64;
                                  search_range::Tuple{Float64, Float64} = (0.5, 4.0))
    
    println("\n[FuelTaxNeur - EQUILIBRIUM] Initiating search for revenue-neutral fuel tax...")
    
    # Define an internal closure representing the objective distance function
    function f_obj(tax_fuel_guess::Float64)
        
        # Impose the candidate fuel tax onto the counterfactual model struct
        mp_guess = UpdateParams.apply_fuel_tax_policy(mp_target, up; tax_fuel = tax_fuel_guess)
        
        # Calculate full market clearing equilibrium outcomes for the candidate tax
        res = Welfare.cal_welfare(mp_guess, mi, up, wp, ic)
        
        # Determine the deviation from the revenue neutrality target
        diff = res.outcomes.total_revenue - target_revenue
        println("  -> [Equilibrium] Testing Fuel Tax: $(round(tax_fuel_guess, digits=8)) | Revenue Diff: $(round(diff, digits=8))")
        
        return diff
    end
    
    # Utilize bracketed root-finding logic to locate the precise zero-deviation tax rate
    optimal_tax_fuel = find_zero(f_obj, search_range, xatol=1e-5, atol=1e-3)
    println("[FuelTaxNeur - EQUILIBRIUM] ✅ Optimal Fuel Tax Found: $(round(optimal_tax_fuel, digits=8))")
    
    # Perform a final definitive evaluation utilizing the optimized root
    mp_final = UpdateParams.apply_fuel_tax_policy(mp_target, up; tax_fuel = optimal_tax_fuel)
    final_res = Welfare.cal_welfare(mp_final, mi, up, wp, ic)
   
    return (; optimal_tax_fuel, final_res.outcomes, final_res.mp_cf, final_res.sol)
end

"""
Locates a revenue-neutral fuel tax multiplier assuming fixed exogenous prices (Naive expectation).

Parameters:
- `::Val{:Fixed_price}`: Type matching parameter targeting the mechanical expectation sequence.
- `mp_target_naive`: The counterfactual ModelParameter struct featuring preset naive prices.
- `mi`: The ModelIndex struct.
- `up`: The UtilityParameter struct.
- `wp`: The WelfareParams struct.
- `ic`: The InitialCondition struct.
- `target_revenue`: The target baseline revenue scalar to match.
- `search_range`: Tuple defining the root-finding boundaries for the fuel tax multiplier.

Returns:
- A NamedTuple comprising the expected fuel tax, naive equilibrium outcomes, counterfactual parameter set, and null solution array.
"""
function find_revenue_neutral_tax(::Val{:Fixed_price}, mp_target_naive::ModelParameter, mi::ModelIndex, 
                                  up::UtilityParameter, wp::WelfareParams, ic::Bellman.InitialCondition, 
                                  target_revenue::Float64; search_range::Tuple{Float64, Float64} = (0.5, 4.0))
   
    println("\n[FuelTaxNeur - NAIVE] Initiating search for revenue-neutral fuel tax (Fixed Prices)...")
    
    # Define an internal closure assessing revenue discrepancy absent general equilibrium
    function f_obj(tax_fuel_guess::Float64)
        
        # Impose the candidate fuel tax onto the fixed-price parameter struct
        mp_guess = UpdateParams.apply_fuel_tax_policy(mp_target_naive, up; tax_fuel = tax_fuel_guess)
        
        # Trigger the non-clearing mechanical welfare calculator
        res = Welfare.cal_welfare(Val(:Fixed_price), mp_guess, mi, up, wp, ic)
        
        # Determine the deviation from the revenue neutrality target
        diff = res.outcomes.total_revenue - target_revenue
        println("  -> [Naive] Testing Fuel Tax: $(round(tax_fuel_guess, digits=8)) | Revenue Diff: $(round(diff, digits=8))")
        
        return diff
    end
    
    # Isolate the zero-deviation tax rate through continuous bisection
    optimal_tax_fuel = find_zero(f_obj, search_range, xatol=1e-5, atol=1e-3)
    println("[FuelTaxNeur - NAIVE] ✅ Optimal Fuel Tax Found: $(round(optimal_tax_fuel, digits=8))")
    
    # Finalize and cache the parameters locking the optimum derived rate
    mp_final = UpdateParams.apply_fuel_tax_policy(mp_target_naive, up; tax_fuel = optimal_tax_fuel)
    final_res = Welfare.cal_welfare(Val(:Fixed_price), mp_final, mi, up, wp, ic)
    
    return (; optimal_tax_fuel, final_res.outcomes, final_res.mp_cf, final_res.sol)
end

end # module FuelTaxNeur