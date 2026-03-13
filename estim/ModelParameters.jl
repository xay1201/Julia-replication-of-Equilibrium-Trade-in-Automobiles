# ===============================================

# ===============================================
module ModelParameters

    using DataFrames, LinearAlgebra, SparseArrays, ComponentArrays

    # export
    export  ModelParameter, DrivingParameter, ModelIndex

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


    Base.@kwdef mutable struct DrivingParameter
        specification::String = "struc_estim"

        # α: direct utility from ownership of car considering car's age
        age::Float64 = .0
        age_sq::Float64 = .0

        # τ: consumer type fixed effect 
        cnsm_fe::Vector{Float64} = [.0]

        # μ: sensitivity of dirving kilometre to fuel price
        sens_fuelp::Vector{Float64} = [.0]

        # γ: car type fixed effect
        car_fe::Vector{Float64} = [.0]
    end

    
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


    function update_mp(mp::ModelParameter, pvec::ComponentArray)
        T_pvec = eltype(pvec)
        T_mp = eltype(mp.u0)

        if T_pvec == T_mp
            #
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
            #
            old_kwargs = NamedTuple{propertynames(mp)}(Tuple(getproperty(mp, p) for p in propertynames(mp)))

            #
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
            
            merged_kwargs = merge(old_kwargs, updates)

            return ModelParameter(; merged_kwargs...)
        end
    end


end # end of module ModelParameter

