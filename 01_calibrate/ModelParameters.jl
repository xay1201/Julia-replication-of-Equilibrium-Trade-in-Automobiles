module ModelParameters

using DataFrames, LinearAlgebra, SparseArrays, ComponentArrays

export  ModelParameter, DrivingParameter, ModelIndex

"""
Stores all structural parameters, taxes, and configurations for the equilibrium model.

Fields:
- `endo_scrap`: Boolean indicating whether endogenous scrapping is active.
- `fix_price`: Boolean indicating whether prices are held fixed.
- `llog_scrap`: Boolean configuration for log-sum scaling of scraps.
- `fuel_effcy`: Vector of fuel efficiency measurements per car type.
- `tax_fuel`: The applied tax rate on fuel.
- `price_fuel`: The retail price of fuel.
- `price_fuel_notax`: The base pre-tax price of fuel.
- `num_cnsm_type`: Total number of consumer demographic groupings.
- `share_cnsm_type`: Population share assigned to each consumer group.
- `label_cnsmtype`: Descriptive string labels for consumer groupings.
- `u0`: Matrix mapping baseline utility values.
- `u_age`: Matrix mapping linear utility depreciation with car age.
- `u_age_sq`: Matrix mapping quadratic utility depreciation with car age.
- `u_even`: Matrix mapping utility penalties for inspection years.
- `u_nocar`: Vector mapping base utilities for the no-car outside option.
- `μ`: Vector indicating the marginal utility of income per consumer type.
- `num_car`: Total possible unique car permutations.
- `num_car_type`: Total distinct structural vehicle categories.
- `num_car_age`: Vector tracking allowed ages per car type.
- `label_cartype`: String labels for car types.
- `tax_carva`: The Value Added Tax applied to car purchases.
- `tax_caracq_low`: The lower-tier acquisition tax rate.
- `tax_caracq_high`: The upper-tier acquisition tax rate.
- `tax_caracq_kink`: The threshold defining the boundary between low and high tax tiers.
- `price_newcar`: Vector of post-tax prices for brand new cars.
- `price_scrap`: Vector of scrap returns per car type.
- `price_newcar_notax`: Vector of pre-tax manufacturing costs for new cars.
- `price_scrap_notax`: Vector of pre-tax scrap returns per car type.
- `price_init`: Vector containing initial baseline prices mapping endogenous used markets.
- `car_agebar`: Vector tracking maximum survival ages per car type.
- `acc_0`: Base probability logit index for suffering an accident.
- `acc_age`: Age multiplier modifying accident probabilities.
- `acc_even`: Multiplier capturing inspection-driven structural failure.
- `trdcst_sell`: Base fixed transaction cost incurred when selling a vehicle.
- `trdcst_sell_per`: Variable percentage cost mapped to sales values.
- `trdcst_sell_age`: Variable age-linked deterioration scalar on sales prices.
- `trdcst_sell_evt`: Fixed scalar subtracting value during active inspection events.
- `trdcst_buy`: Base fixed transaction cost incurred during purchasing.
- `trdcst_buy_per`: Variable percentage markup applied to retail buying.
- `trdcst_psy`: Vector of psychological adjustment friction costs per consumer type.
- `trdcst_psynocar`: Vector of supplementary transition frictions exiting the no-car state.
- `trdcst_nocarsc`: Vector of scale calibration parameters adjusting no-car conditions.
- `pop_dk`: Aggregate scalar defining the modeled population scale.
- `beta`: Annual discount factor for value iteration routines.
- `sigma`: Gumbel variance scaling parameter shaping primary choices.
- `sigma_s`: Gumbel variance scaling parameter nested within the scraping nest.
"""
Base.@kwdef mutable struct ModelParameter{F <: Real}

    # switch
    endo_scrap::Bool = true
    fix_price::Bool = false
    llog_scrap::Bool = true

    # fuel
    fuel_effcy::Vector{Float64} = [.0]
    tax_fuel::Float64 = 1.34
    price_fuel::Float64 = .0
    price_fuel_notax::Float64 = .0

    ## consumer parameters
    # attribute
    num_cnsm_type::Int = 8
    share_cnsm_type::Vector{Float64} = [.0]
    label_cnsmtype::Vector{String} = [""]
    # utility
    u0::Matrix{F} = zeros(8, 4)
    u_age::Matrix{F} = zeros(8, 4)
    u_age_sq::Matrix{Float64} = zeros(8, 4)
    u_even::Matrix{F} = zeros(8, 4)
    u_nocar::Vector{Float64} = [.0]
    μ::Vector{F} = ones(8)

    ### car parameters
    # car attribute
    num_car::Int = 100
    num_car_type::Int = 4
    num_car_age::Vector{Int} = [0]
    label_cartype::Vector{String} = [""]
    # tax for car
    tax_carva::Float64 = 0.25
    tax_caracq_low::Float64 = 1.05
    tax_caracq_high::Float64 = 1.8
    tax_caracq_kink::Float64 = 81.0
    # price for car
    price_newcar::Vector{Float64} = [.0]
    price_scrap::Vector{Float64} = [.0]
    price_newcar_notax::Vector{Float64} = [.0]
    price_scrap_notax::Vector{Float64} = [.0]
    price_init::Vector{Float64} = [.0]
    car_agebar::Vector{Int} = [0]
    # accident probability
    acc_0::Vector{F} = [.0]
    acc_age::Vector{F} = [.0]
    acc_even::Vector{Float64} = [.0]

    ## trade cost
    # trade cost of selling
    trdcst_sell::F = .0
    trdcst_sell_per::Float64 = .0
    trdcst_sell_age::Float64 = .0
    trdcst_sell_evt::F = .0 
    # trade cost of buying 
    trdcst_buy::Float64 = .0
    trdcst_buy_per::Float64 = .0
    trdcst_psy::Vector{F} = [.0]
    trdcst_psynocar::Vector{F} = [.0]
    trdcst_nocarsc::Vector{Float64} = [.0]

    # others
    pop_dk::Float64 = 2.5
    beta::Float64 = 0.95
    sigma::Float64 = 1.0
    sigma_s::F = 1.0
end

"""
Stores state space indices, decision space mappings, and transition indicator matrices.

Fields:
- `num_state`: Pre-trade state matrix total capacity dimension.
- `num_decision`: Defined action matrix dimension.
- `num_pstrd`: Post-trade matrix total dimension bounds.
- `num_endoprice`: Vector length tracking endogenous clearing assets.
- `num_mp`: Cardinal limit indicating active estimation parameters.
- `state_index`: Table matching numeric IDs to distinct physical states.
- `excluk_index`: Collection linking to states defined prior to absolute failure conditions.
- `cluk_index`: Links capturing terminal failure state events.
- `nocar_index`: Discrete identifier corresponding to an outside-option empty garage.
- `sta_owncar`: Filter aggregating structural indexes explicitly modeling ownership.
- `sta_case_scrp`: Identifiers capturing structural end-of-life status values.
- `decision_index`: Table matching numeric actions defining transition intentions.
- `keep_index`: Designated single-index defining status-quo continuity.
- `newcar_index`: References capturing acquisition targeting zero-age assets.
- `usedcar_index`: Identifiers tracking trade actions for fully depreciated inventory.
- `purge_index`: Designated single-index defining terminal exits from ownership.
- `deci_trd`: Aggregated combinations defining an active market trade.
- `pstrd_index`: Table dictating mappings resulting immediately following transactions.
- `pst_newcar`: Target positions for agents capturing fresh retail.
- `pst_usedcar`: Resultant conditions mapping secondary exchanges.
- `pst_nocar`: Reference defining absolute asset absence.
- `pst_car_bytype`: Logical groupings classifying conditions across unique structural types.
- `Q_noacc`: Sparse generator resolving standard aging absent a catastrophe.
- `Q_acc`: Sparse layout executing age resets following a systemic catastrophe.
- `dQ`: Transitional difference metric capturing shift potentials.
- `col_noacc`: Sub-indices supporting transition construction blocks.
- `col_acc`: Indices mapping failure reset pathways.
- `F_noacc`: Identity framework enabling value generation across continuous loops.
- `F_acc`: Mapping tracking destructive probability reset behaviors.
- `dF`: Dynamic probability offset indicating state-failure differentials.
"""
Base.@kwdef mutable struct ModelIndex
    num_state::Int = 0
    num_decision::Int = 0
    num_pstrd::Int = 0
    num_endoprice::Int = 0
    num_mp::Int = 131

    # state index and its subdivision
    state_index::DataFrame = DataFrame()
    excluk_index::Vector{Int} = [0]
    cluk_index::Vector{Int} = [0]
    nocar_index::Int = 101
    sta_owncar::Vector{Int} = [0]
    sta_case_scrp::Vector{Int} = [0]

    # decision index and its subdivision
    decision_index::DataFrame = DataFrame()
    keep_index::Int = 1
    newcar_index::Vector{Int} = [0]
    usedcar_index::Vector{Int} = [0]
    purge_index::Int = 102
    deci_trd::Vector{Int} = [0]
    
    # post trade index and its subdivision
    pstrd_index::DataFrame = DataFrame()
    pst_newcar::Vector{Int} = [0]
    pst_usedcar::Vector{Int} = [0]
    pst_nocar::Int = 101
    pst_car_bytype::Vector{Vector{Int}} = [[0]]

    # indicator matrix used to get bellman equation
    Q_noacc::SparseArrays.SparseMatrixCSC{Float64, Int64} = spzeros(Float64, Int64, 2, 2)
    Q_acc::SparseArrays.SparseMatrixCSC{Float64, Int64} = spzeros(Float64, Int64, 2, 2)
    dQ::SparseArrays.SparseMatrixCSC{Float64, Int64} = spzeros(Float64, Int64, 2, 2)
    col_noacc::Vector{Int} = [0]
    col_acc::Vector{Int} = [0]
    
    #
    F_noacc::SparseArrays.SparseMatrixCSC{Float64, Int64} = spzeros(Float64, Int64, 2, 2)
    F_acc::SparseArrays.SparseMatrixCSC{Float64, Int64} = spzeros(Float64, Int64, 2, 2)
    dF::SparseArrays.SparseMatrixCSC{Float64, Int64} = spzeros(Float64, Int64, 2, 2)

end

"""
Updates the model parameter structure using values from an optimization parameter vector.

Parameters:
- `mp`: The existing ModelParameter struct to be updated.
- `pvec`: A ComponentArray containing the new parameter values to map into the struct.

Returns:
- An updated `ModelParameter` object reflecting the optimized states.
"""
function update_mp(mp::ModelParameter, pvec::ComponentArray)
    T_pvec = eltype(pvec)
    T_mp = eltype(mp.u0)

    # Apply mutations resolving direct type consistency parameters natively
    if T_pvec == T_mp
        mp.u0 = Matrix(pvec.u0);
        mp.u_age = Matrix(pvec.u_age);
        mp.u_even = Matrix(pvec.u_even);
        
        mp.trdcst_sell = pvec.trdcst_sell;
        mp.trdcst_sell_evt = pvec.trdcst_sell_evt;
        
        mp.trdcst_psy = Vector(pvec.trdcst_psy);
        mp.trdcst_psynocar = Vector(pvec.trdcst_psynocar); 
        
        mp.μ = Vector(pvec.μ);
        mp.sigma_s = pvec.sigma_s;
        
        mp.acc_0 = Vector(pvec.acc_0);
        mp.acc_age = Vector(pvec.acc_age);
        
        return mp
    else        
        # Isolate existing fields mapping static parameter definitions
        old_kwargs = NamedTuple{propertynames(mp)}(Tuple(getproperty(mp, p) for p in propertynames(mp)))

        # Capture differentiated updates mapped explicitly
        updates = (;
            u0 = Matrix(pvec.u0),
            u_age = Matrix(pvec.u_age),
            u_even = Matrix(pvec.u_even),
            trdcst_sell = pvec.trdcst_sell,
            trdcst_sell_evt = pvec.trdcst_sell_evt,
            trdcst_psy = Vector(pvec.trdcst_psy),
            trdcst_psynocar = Vector(pvec.trdcst_psynocar), 
            μ = Vector(pvec.μ),
            sigma_s = pvec.sigma_s,
            acc_0 = Vector(pvec.acc_0),
            acc_age = Vector(pvec.acc_age)
        )
        
        # Formulate the merged replacement array integrating static and new fields
        merged_kwargs = merge(old_kwargs, updates)

        return ModelParameter(; merged_kwargs...)
    end
end

end # end of module ModelParameter