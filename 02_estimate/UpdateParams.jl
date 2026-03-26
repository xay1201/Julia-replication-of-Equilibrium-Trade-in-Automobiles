module UpdateParams

using DataFrames
using ModelParameters

export DrivingParameter, UtilityParameter, gen_dri_params, gen_util_params, calc_pcar_aftertax, calc_pcar_notax, apply_car_tax_policy!, apply_car_tax_policy, apply_fuel_tax_policy!, apply_fuel_tax_policy

"""
Stores the reduced-form estimation parameters pertaining to driving utilization.

Fields:
- `specification`: String denoting the empirical model configuration.
- `β0`: Scalar intercept for baseline driving behavior.
- `β_age`: Scalar coefficient linking car age to driving distance.
- `β_age_sq`: Scalar coefficient mapping quadratic car age depreciation effects on driving.
- `β_price`: Scalar coefficient linking driving cost to utilization.
- `β_cnsm`: Vector of demographic heterogeneity intercepts.
- `β_car`: Vector of physical vehicle type intercepts.
- `β_cnsm_price`: Vector mapping variable price sensitivities across demographic cohorts.
"""
Base.@kwdef mutable struct DrivingParameter
    specification::String = "struc_estim"
    β0::Float64 = .0
    β_age::Float64 = .0
    β_age_sq::Float64 = .0
    β_price::Float64 = .0
    β_cnsm::Vector{Float64} = [.0]
    β_car::Vector{Float64} = [.0]
    β_cnsm_price::Vector{Float64} = [.0]
end

"""
Stores deeply structural utility parameters analytically isolated from reduced-form estimates.

Fields:
- `ϕ`: Vector denoting the non-linear curvature of driving utility.
- `γ0`: Matrix holding baseline driving utilities conditional on household and car type.
- `γ1`: Vector representing the utility depreciation penalty per year of vehicle age.
- `α0`: Matrix identifying the baseline static ownership utility.
- `α1`: Matrix linking car age linearly to static ownership utility.
- `α2`: Matrix mapping quadratic aging penalties onto static ownership utility.
"""
Base.@kwdef mutable struct UtilityParameter
        ϕ::Vector{Float64} = [.0]
        γ0::Matrix{Float64} = [.0 .0]
        γ1::Vector{Float64} = [.0]
        α0::Matrix{Float64} = [.0 .0]
        α1::Matrix{Float64} = [.0 .0]
        α2::Matrix{Float64} = [.0 .0]
end

"""
Constructs the DrivingParameter struct from an estimated coefficients table.

Parameters:
- `dri_est`: DataFrame encapsulating regression coefficients.
- `mp`: The primary ModelParameter struct dictating structural dimensions.

Returns:
- `dp`: Populated DrivingParameter struct.
"""
function gen_dri_params(dri_est::DataFrame, mp::ModelParameter)

    dp = DrivingParameter()

    # Extract universal scalars governing baseline levels and average price sensitivities
    dp.β0 = dri_est[dri_est.Row .== "(Intercept)", :Estimate][1]
    dp.β_price = dri_est[dri_est.Row .== "ppk", :Estimate][1]

    # Extract aging depreciation gradients
    dp.β_age = dri_est[dri_est.Row .== "pt_car_age", :Estimate][1]
    dp.β_age_sq = dri_est[dri_est.Row .== "pt_car_age_sq", :Estimate][1]

    # Construct the heterogeneous baseline driving array evaluating specific demographic strings
    β0 = fill(dp.β0, mp.num_cnsm_type) 
    β1 = vcat([0], dri_est[occursin.(r"^tau_cat_[0-9]", dri_est.Row), :Estimate])
    dp.β_cnsm = β0 .+ β1

    # Construct demographic-specific price sensitivities
    μ0 = fill(dp.β_price, mp.num_cnsm_type) 
    μ1 = vcat([0], dri_est[occursin.(r"ppk:tau_cat_[0-9]", dri_est.Row), :Estimate])
    dp.β_cnsm_price = μ0 .+ μ1

    # Isolate structural effects tied inherently to vehicle types
    dp.β_car = dri_est[occursin.(r"pt_car_type_cat_[0-9]", dri_est.Row), :Estimate]

    return dp
end

"""
Analytically translates reduced-form driving estimates into deep structural parameters.

Parameters:
- `dp`: The populated DrivingParameter struct.
- `mp`: The ModelParameter struct dictating structural dimensions and exogenous prices.

Returns:
- `up`: Populated UtilityParameter struct containing deep invariants.
"""
function gen_util_params(dp::DrivingParameter, mp::ModelParameter)
    up = UtilityParameter()

    # Invert the marginal utility of income relative to driving costs to extract curvature parameter
    up.ϕ = mp.μ ./ dp.β_cnsm_price

    # Formulate demographic and vehicle baselines into a joint initial driving utility matrix
    d0 = dp.β_cnsm .+ dp.β_car'   
    up.γ0 = -d0 .* up.ϕ           
    
    # Scale age interactions using the extracted curvature
    up.γ1 = -dp.β_age .* up.ϕ     

    # Formulate the objective cost per kilometer based on exogenous fuel prices and engine efficiency
    pkm = (mp.price_fuel ./ mp.fuel_effcy) .* 1000.0  

    # Construct the net utility core governing dynamic marginal decisions
    net_drive_cost = up.γ0 .- (mp.μ .* pkm')

    # Resolve pure ownership structural terms by extracting dynamic net driving terms
    up.α2 = mp.u_age_sq .+ (1.0 ./ (2.0 .* up.ϕ)) .* (up.γ1 .^ 2)
    up.α1 = mp.u_age .+ (up.γ1 ./ up.ϕ) .* net_drive_cost
    up.α0 = mp.u0 .+ (1.0 ./ (2.0 .* up.ϕ)) .* (net_drive_cost .^ 2)

    return up
end
    
"""
Computes the final retail price applying a tiered tax system over a theoretical manufacturing cost.

Parameters:
- `price_notax`: The base manufacturing value.
- `tax_kink`: The threshold segmenting low and high tax brackets.
- `tax_low`: The proportional rate applied beneath the kink threshold.
- `tax_high`: The proportional rate applied above the kink threshold.
- `tax_vat`: Standard uniform value added tax rate.

Returns:
- A Float64 scalar reflecting the final post-tax retail price.
"""
function calc_pcar_aftertax(price_notax::Float64, tax_kink::Float64, tax_low::Float64, tax_high::Float64, tax_vat::Float64)
    
    # Apply baseline value added tax onto the manufacturing cost
    price_with_vat = price_notax * (1.0 + tax_vat)
    
    # Apply tiered registration taxes based on pre-defined bracket kink thresholds
    if price_with_vat <= tax_kink
        return (1.0 + tax_low) * price_with_vat
    else
        return (1.0 + tax_high) * price_with_vat - (tax_high - tax_low) * tax_kink
    end
end

"""
Inverts the tiered tax system identifying manufacturing costs originating from retail bounds.

Parameters:
- `price_incl_taxes`: The final observable retail price.
- `tax_kink`: The threshold segmenting low and high tax brackets.
- `tax_low`: The proportional rate applied beneath the kink threshold.
- `tax_high`: The proportional rate applied above the kink threshold.
- `tax_vat`: Standard uniform value added tax rate.

Returns:
- A Float64 scalar detailing the theoretical pre-tax manufacturing cost.
"""
function calc_pcar_notax(price_incl_taxes::Float64, tax_kink::Float64, tax_low::Float64, tax_high::Float64, tax_vat::Float64)
    
    # Isolate the exact retail boundary delineating the progressive tax bands
    price_paid_at_cutoff = (1.0 + tax_low) * tax_kink
    
    # Perform geometric tax inversion based on segment position
    if price_incl_taxes <= price_paid_at_cutoff
        return price_incl_taxes / ((1.0 + tax_low) * (1.0 + tax_vat))
    else
        numer = price_incl_taxes + (tax_high - tax_low) * tax_kink
        denom = (1.0 + tax_vat) * (1.0 + tax_high)
        return numer / denom
    end
end

"""
Mutates the active ModelParameter struct accommodating counterfactual acquisition tax policies.

Parameters:
- `mp`: The targeted ModelParameter struct.
- `tax_caracq_low`: Modified low-tier scalar.
- `tax_caracq_high`: Modified high-tier scalar.
- `tax_caracq_kink`: Modified segment boundary.
- `tax_carva`: Modified VAT scalar.

Returns:
- The updated ModelParameter object reflecting transformed new car prices.
"""
function apply_car_tax_policy!(mp::ModelParameter; 
                               tax_caracq_low::Union{Float64, Nothing} = nothing, 
                               tax_caracq_high::Union{Float64, Nothing} = nothing, 
                               tax_caracq_kink::Union{Float64, Nothing} = nothing, 
                               tax_carva::Union{Float64, Nothing} = nothing)
                               
    # Dynamically inject designated tax variations
    !isnothing(tax_caracq_low)  && (mp.tax_caracq_low = tax_caracq_low)
    !isnothing(tax_caracq_high) && (mp.tax_caracq_high = tax_caracq_high)
    !isnothing(tax_caracq_kink) && (mp.tax_caracq_kink = tax_caracq_kink)
    !isnothing(tax_carva)       && (mp.tax_carva = tax_carva)
                               
    # Regenerate all endogenous new vehicle prices retaining origin manufacturing costs
    for j in 1:mp.num_car_type
        notax_price = mp.price_newcar_notax[j] 
        
        mp.price_newcar[j] = calc_pcar_aftertax(notax_price, 
                                                mp.tax_caracq_kink, 
                                                mp.tax_caracq_low, 
                                                mp.tax_caracq_high, 
                                                mp.tax_carva)
    end
 
    return mp
end

"""
Generates an independent ModelParameter struct incorporating targeted acquisition tax scenarios.

Parameters:
- `mp`: The reference ModelParameter struct.
- `kwargs`: Variable keyword arguments defining specific tax manipulations.

Returns:
- A deep copy of the initialized struct embedding finalized prices without mutating originals.
"""
function apply_car_tax_policy(mp::ModelParameter; kwargs...)
    
    # Establish a clean clone enabling safe counterfactual permutations
    mp_cf = deepcopy(mp)
    
    # Manipulate the derived copy using the in-place routing logic
    apply_car_tax_policy!(mp_cf; kwargs...)
    
    return mp_cf
end

"""
Mutates structural parameters integrating counterfactual fuel costs and modifying deeper utility forms.

Parameters:
- `mp`: The targeted ModelParameter struct.
- `up`: The supporting UtilityParameter struct required to parse deep invariant updates.
- `tax_fuel`: The modified mechanical tax rate applied to fuels.

Returns:
- The updated ModelParameter object encompassing altered driving and holding utilities.
"""
function apply_fuel_tax_policy!(mp::ModelParameter, up::UtilityParameter; 
                                tax_fuel::Union{Float64, Nothing} = nothing)
   
    # Assimilate variations dictating retail fuel expenditures
    if !isnothing(tax_fuel)
        mp.tax_fuel = tax_fuel
        mp.price_fuel = mp.price_fuel_notax * (1.0 + mp.tax_fuel)
    end
    
    # Reconfigure real cost arrays anchoring physical efficiency maps
    pkm = (mp.price_fuel ./ mp.fuel_effcy) .* 1000.0
    
    # Extract differential net operating utility mapping dynamic changes in fuel cost
    net_drive_cost = up.γ0 .- (mp.μ .* pkm')
    
    # Resync analytical structural parameters mapping back to reduced form baseline requirements
    mp.u0 .= up.α0 .- (1.0 ./ (2.0 .* up.ϕ)) .* (net_drive_cost .^ 2)
    mp.u_age .= up.α1 .- (up.γ1 ./ up.ϕ) .* net_drive_cost
    
    return mp
end

"""
Generates an independent ModelParameter struct incorporating counterfactual fuel environments.

Parameters:
- `mp`: The reference ModelParameter struct.
- `up`: The associated UtilityParameter struct tracking deep invariants.
- `kwargs`: Variable keyword arguments mapping specific fuel cost interventions.

Returns:
- A deep copy of the structural parameters incorporating utility offsets absent origin mutation.
"""
function apply_fuel_tax_policy(mp::ModelParameter, up::UtilityParameter; kwargs...)
    
    # Extract independent memory array preserving parallel operational flows
    mp_cf = deepcopy(mp)
    
    # Trigger nested utility translation logic directly upon clone
    apply_fuel_tax_policy!(mp_cf, up; kwargs...)
    
    return mp_cf
end

"""
Manipulates initial endogenous market price structures mechanically mapping corresponding new car retail drops.

Parameters:
- `mp_cf`: The counterfactual ModelParameter array housing adjusted exogenous limits.
- `mp_baseline`: The reference baseline array containing prior operational equilibrium bounds.
- `mi`: The ModelIndex struct.

Returns:
- The counterfactual struct natively updated exhibiting purely mechanical used market adaptations.
"""
function apply_naive_price_scaling!(mp_cf::ModelParameter, mp_baseline::ModelParameter, mi::ModelIndex)
    
    # Iterate across state spaces evaluating strict linear proportionality constraints
    for (i, state_idx) in enumerate(mi.usedcar_index)
        car_type = mi.pstrd_index.type[state_idx-1] 
        ratio = mp_cf.price_newcar[car_type] / mp_baseline.price_newcar[car_type]
        mp_cf.price_init[i] = mp_baseline.price_init[i] * ratio
    end
    
    return mp_cf
end

end