module Plot

using Contour: contours, levels, lines, coordinates
using DataFrames, CairoMakie, AlgebraOfGraphics
using ModelParameters, GraphData

"""
Plots the predicted versus actual market shares separated by consumer groups and car types.

Parameters:
- `mrkshr_mod`: Matrix detailing model-generated market shares.
- `mrkshr_data`: Matrix detailing observed data market shares.
- `mp`: The ModelParameter struct holding string labels.
- `save_path`: String defining the output filepath.

Returns:
- `fig`: The generated Makie Figure object.
"""
function plot_fit_market_shares(mrkshr_mod::Matrix{Float64}, mrkshr_data::Matrix{Float64}, mp::ModelParameter, save_path::String)

    # Compile arrays referencing textual categories
    label_cartype = vcat(string.(mp.label_cartype), ["No car"])
    label_cnsmtype = string.(mp.label_cnsmtype)
    
    num_tau, num_cars = size(mrkshr_mod)

    # Preallocate an empty table structured for algebraic mappings
    df_plot = DataFrame(ConsumerType = String[], CarType = String[], Source = String[], Share = Float64[])
    
    # Interleave simulation and observation data sequences
    for tau in 1:num_tau
        for c in 1:num_cars
            push!(df_plot, (label_cnsmtype[tau], label_cartype[c], "Model", mrkshr_mod[tau, c] * 100.0))
            push!(df_plot, (label_cnsmtype[tau], label_cartype[c], "Data", mrkshr_data[tau, c] * 100.0))
        end
    end

    # Apply specialized graphing themes
    set_aog_theme!()
    
    # Define plotting aesthetics anchoring visual groupings
    plt = data(df_plot) * mapping(
              :CarType => sorter(label_cartype), 
              :Share => "Market Share (%)",                    
              color = :Source => sorter(["Data", "Model"]),               
              dodge = :Source => sorter(["Data", "Model"]),               
              layout = :ConsumerType => sorter(label_cnsmtype)         
          ) * visual(BarPlot)                  

    # Finalize render properties defining grid geometry
    fig = draw(plt, 
               scales(Color = (; palette = ["#0072BD", "#D95319"]),
                      Layout = (; palette = wrapped(cols = 4))),
               facet = (; linkyaxes = :all), 
               axis = (; xticklabelrotation = pi/4), 
               figure = (; size = (1200, 600)))

    # Output visual render to external storage
    save(save_path, fig, px_per_unit = 3)
    
    return fig
end

"""
Plots aggregated market shares spanning the whole population.

Parameters:
- `mrkshr_mod`: Matrix detailing model-generated market shares.
- `mrkshr_data`: Matrix detailing observed data market shares.
- `mp`: The ModelParameter struct.
- `save_path`: String defining the output filepath.

Returns:
- `fig`: The generated Makie Figure object.
"""
function plot_market_shares_agg(mrkshr_mod::Matrix{Float64}, mrkshr_data::Matrix{Float64}, mp::ModelParameter, save_path::String)
    
    # Compress fractional variations isolating purely type-level allocations
    agg_mod = vec(sum(mrkshr_mod, dims=1))
    agg_data = vec(sum(mrkshr_data, dims=1))
    
    label_cartype = vcat(string.(mp.label_cartype), ["No car"])
    num_cars = length(label_cartype)

    df_plot = DataFrame(CarType = String[], Source = String[], Share = Float64[])
    
    # Standardize values conforming to percentage scales
    for c in 1:num_cars
        push!(df_plot, (label_cartype[c], "Model", agg_mod[c] * 100.0))
        push!(df_plot, (label_cartype[c], "Data", agg_data[c] * 100.0))
    end

    set_aog_theme!()
    
    # Formulate bar charts discriminating purely data versus model inputs
    plt = data(df_plot) * mapping(
              :CarType => sorter(label_cartype), 
              :Share,                        
              color = :Source => sorter(["Data", "Model"]),               
              dodge = :Source => sorter(["Data", "Model"])
          ) * visual(BarPlot)                  

    # Complete figure layout enforcing uniform visual elements
    fig = draw(plt, 
               scales(Color = (; palette = ["#0072BD", "#D95319"])),
               axis = (; title = "Aggregated Market Shares", ylabel = "Market share (%)"))

    save(save_path, fig, px_per_unit = 3)
    
    return fig
end

"""
Plots a 45-degree scatter mapping observed against predicted market shares.

Parameters:
- `mrkshr_mod`: Matrix detailing predicted market shares.
- `mrkshr_data`: Matrix detailing actual market shares.
- `mp`: The ModelParameter struct.
- `save_path`: String defining the output filepath.

Returns:
- `fig`: The generated Makie Figure object.
"""
function plot_market_shares_45(mrkshr_mod::Matrix{Float64}, mrkshr_data::Matrix{Float64}, mp::ModelParameter, save_path::String)
    
    label_cartype = vcat(string.(mp.label_cartype), ["No car"])
    label_cnsmtype = string.(mp.label_cnsmtype)
   
    num_tau, num_cars = size(mrkshr_mod)

    df_plot = DataFrame(ConsumerType = String[], CarType = String[], ActualShare = Float64[], PredictedShare = Float64[])
    
    # Collect paired values delineating model deviations
    for tau in 1:num_tau
        for c in 1:num_cars
            push!(df_plot, (label_cnsmtype[tau], label_cartype[c], mrkshr_data[tau, c] * 100.0, mrkshr_mod[tau, c] * 100.0))
        end
    end

    # Determine upper bounds securing an equitable symmetric grid
    max_share = max(maximum(df_plot.ActualShare), maximum(df_plot.PredictedShare))
    axis_limit = max_share * 1.05

    set_aog_theme!()
    
    # Map scatter properties mapping specific vehicles across color fields
    plt = data(df_plot) * mapping(
              :ActualShare => "Actual market share (%)",
              :PredictedShare => "Predicted market share (%)",
              color = :CarType => sorter(label_cartype)
          ) * visual(Scatter, markersize = 12)

    # Define color ranges supporting broad combinatorial contrasts
    fig = draw(plt, 
               scales(Color = (; palette = ["#EDB120", "#77AC30", "black", "green", "red", "#0072BD", "#77AC30", "#4DBEEE", "#A2142F"])),
               axis = (; aspect = 1, limits = (0, axis_limit, 0, axis_limit)),
               figure = (; size = (800, 800)))

    # Implement geometric equivalence line depicting perfect prediction
    ablines!(fig.grid[1, 1].axis, 0, 1, color = :black, linestyle = :dash, linewidth = 2)

    save(save_path, fig, px_per_unit = 3)
    
    return fig
end

"""
Plots the distribution of vehicle purchases broken down by car age and type.

Parameters:
- `purch_mat_mod`: Matrix detailing model-generated purchase distributions.
- `purch_mat_data`: Matrix detailing observed data purchase distributions.
- `mp`: The ModelParameter struct.
- `save_path`: String defining the output filepath.

Returns:
- `fig`: The generated Makie Figure object.
"""
function plot_fit_purchases(purch_mat_mod::Matrix{Float64}, purch_mat_data::Matrix{Float64}, mp::ModelParameter, save_path::String)
    
    label_cartype = string.(mp.label_cartype)
    num_cars = length(label_cartype)
    
    max_age_mod = size(purch_mat_mod, 1)
    max_age_data = size(purch_mat_data, 1)

    # Establish data blocks using vectorized combinations accelerating formatting procedures
    df_data = DataFrame(
        CarType     = repeat(label_cartype, inner = max_age_data),
        Age         = repeat(0:(max_age_data - 1), outer = num_cars),
        Source      = fill("Data", max_age_data * num_cars),
        Probability = vec(purch_mat_data) .* 100.0
    )

    df_mod = DataFrame(
        CarType     = repeat(label_cartype, inner = max_age_mod),
        Age         = repeat(0:(max_age_mod - 1), outer = num_cars),
        Source      = fill("Model", max_age_mod * num_cars),
        Probability = vec(purch_mat_mod) .* 100.0
    )

    # Assemble comprehensive tables fusing simulation sequences
    df_plot = vcat(df_data, df_mod)

    set_aog_theme!()
    
    # Target elements anchoring side-by-side grouped bars
    plt = data(df_plot) * mapping(
              :Age => "Age of purchased car", 
              :Probability => "Choice probability (%)",                        
              color = :Source => sorter(["Data", "Model"]),            
              dodge = :Source => sorter(["Data", "Model"]),               
              layout = :CarType => sorter(label_cartype)         
          ) * visual(BarPlot)                  

    # Finalize properties restricting bounds mimicking established paper templates
    fig = draw(plt, 
               scales(Color = (; palette = ["#0072BD", "#D95319"]),
                      Layout = (; palette = wrapped(cols = 2))),
               facet = (; linkyaxes = :all), 
               axis = (; limits = ((-1, 22), nothing)), 
               figure = (; size = (1000, 800)))

    save(save_path, fig, px_per_unit = 3)
    
    return fig
end

"""
Plots the probability of keeping a vehicle as a function of its age.

Parameters:
- `keep_mat_mod`: Matrix detailing model-generated keep probabilities.
- `keep_mat_data`: Matrix detailing observed data keep probabilities.
- `mp`: The ModelParameter struct.
- `save_path`: String defining the output filepath.

Returns:
- `fig`: The generated Makie Figure object.
"""
function plot_fit_keep(keep_mat_mod::Matrix{Float64}, keep_mat_data::Matrix{Float64}, mp::ModelParameter, save_path::String)
    
    label_cartype = string.(mp.label_cartype)
    num_cars = length(label_cartype)
    
    max_age_mod = size(keep_mat_mod, 1)
    max_age_data = size(keep_mat_data, 1)

    # Compose sequential logic targeting sequential physical transitions
    df_data = DataFrame(
        CarType     = repeat(label_cartype, inner = max_age_data),
        Age         = repeat(1:max_age_data, outer = num_cars), 
        Source      = fill("Data", max_age_data * num_cars),
        Probability = vec(keep_mat_data) .* 100.0
    )

    df_mod = DataFrame(
        CarType     = repeat(label_cartype, inner = max_age_mod),
        Age         = repeat(1:max_age_mod, outer = num_cars),
        Source      = fill("Model", max_age_mod * num_cars),
        Probability = vec(keep_mat_mod) .* 100.0
    )

    df_plot = vcat(df_data, df_mod)
    # Strip explicit missing constraints bypassing graphing line ruptures
    filter!(:Probability => x -> !isnan(x), df_plot)

    set_aog_theme!()
    
    # Overlay lines supplemented by structured node markers
    plt = data(df_plot) * mapping(
              :Age => "Age of car", 
              :Probability => "Keep probability (%)",             
              color = :Source => sorter(["Data", "Model"]),               
              marker = :Source => sorter(["Data", "Model"]),               
              layout = :CarType => sorter(label_cartype)   
          ) * visual(ScatterLines, linewidth = 2, markersize = 12)                  

    # Replicate native bounds mapping specific percentage thresholding behaviors
    fig = draw(plt, 
               scales(Color = (; palette = ["#0072BD", "#D95319"]),
                      Marker = (; palette = [:circle, :cross]),
                      Layout = (; palette = wrapped(cols = 2))),
               facet = (; linkyaxes = :all, linkxaxes = :all), 
               axis = (; limits = ((0, 21), (40, 100))), 
               figure = (; size = (1000, 800)))

    save(save_path, fig, px_per_unit = 3)
    
    return fig
end

"""
Plots the probability of scrapping a vehicle as a function of its age.

Parameters:
- `scrap_mat_mod`: Matrix detailing model-generated scrap probabilities.
- `scrap_mat_data`: Matrix detailing observed data scrap probabilities.
- `mp`: The ModelParameter struct.
- `save_path`: String defining the output filepath.

Returns:
- `fig`: The generated Makie Figure object.
"""
function plot_fit_scrap(scrap_mat_mod::Matrix{Float64}, scrap_mat_data::Matrix{Float64}, mp::ModelParameter, save_path::String)
    
    label_cartype = string.(mp.label_cartype)
    num_cars = length(label_cartype)
    
    max_age_mod = size(scrap_mat_mod, 1)
    max_age_data = size(scrap_mat_data, 1)

    # Establish data structures mapping terminal transition likelihoods
    df_data = DataFrame(
        CarType     = repeat(label_cartype, inner = max_age_data),
        Age         = repeat(1:max_age_data, outer = num_cars),
        Source      = fill("Data", max_age_data * num_cars),
        Probability = vec(scrap_mat_data) .* 100.0
    )

    df_mod = DataFrame(
        CarType     = repeat(label_cartype, inner = max_age_mod),
        Age         = repeat(1:max_age_mod, outer = num_cars),
        Source      = fill("Model", max_age_mod * num_cars),
        Probability = vec(scrap_mat_mod) .* 100.0
    )

    df_plot = vcat(df_data, df_mod)
    filter!(:Probability => x -> !isnan(x), df_plot)

    set_aog_theme!()
    
    # Establish mapped scatter-line visuals projecting progressive decay relationships
    plt = data(df_plot) * mapping(
              :Age => "Age of car", 
              :Probability => "Scrap prob. (%)",                        
              color = :Source => sorter(["Data", "Model"]),               
              marker = :Source => sorter(["Data", "Model"]),               
              layout = :CarType => sorter(label_cartype)         
          ) * visual(ScatterLines, linewidth = 2, markersize = 12)                  

    # Frame target window bounding specific percentage magnitudes representing scrappage
    fig = draw(plt, 
               scales(Color = (; palette = ["#0072BD", "#D95319"]),
                      Marker = (; palette = [:circle, :cross]),
                      Layout = (; palette = wrapped(cols = 2))),
               facet = (; linkyaxes = :all, linkxaxes = :all), 
               axis = (; limits = ((0, 21), (0, 40))), 
               figure = (; size = (1000, 800)))

    save(save_path, fig, px_per_unit = 3)
    
    return fig
end

"""
Plots endogenous clearing prices modeling asset depreciation trajectories.

Parameters:
- `mp`: The ModelParameter struct containing base prices.
- `mi`: The ModelIndex struct guiding mapping structures.
- `save_path`: String defining the output filepath.

Returns:
- `fig`: The generated Makie Figure object.
"""
function plot_prices(mp::ModelParameter, mi::ModelIndex, save_path::String)
    
    # Extract string labels for car types
    label_cartype = string.(mp.label_cartype)
    
    df_plot = DataFrame(CarType = String[], Age = Int[], Price = Float64[])

    # Append new car prices at Age 0 mapping origin values
    for c in 1:mp.num_car_type
        push!(df_plot, (label_cartype[c], 0, mp.price_newcar[c]))
    end

    # Safely map endogenous used car prices to corresponding types and ages using the decision index
    used_types = mi.decision_index[mi.usedcar_index, :type]
    used_ages = mi.decision_index[mi.usedcar_index, :age]
    
    for i in 1:length(mi.usedcar_index)
        c = Int(used_types[i])
        a = Int(used_ages[i])
        push!(df_plot, (label_cartype[c], a, mp.price_init[i]))
    end

    # Conclude continuous tracking targeting static depreciated boundaries
    for c in 1:mp.num_car_type
        abar = mp.car_agebar[c]
        push!(df_plot, (label_cartype[c], abar, mp.price_scrap[c]))
    end

    # Format ordering constraints averting overlapping drawing sequences
    sort!(df_plot, [:CarType, :Age])

    set_aog_theme!()
    
    # Integrate multi-line profiles depicting asset decay slopes
    plt = data(df_plot) * mapping(
              :Age => "Car age", 
              :Price => "Price (1000 DKK)",                        
              color = :CarType => sorter(label_cartype) => "Car Type"
          ) * visual(Lines, linewidth = 2.5)           

    # Draw the figure with specified palettes and limits averting baseline grid overlaps
    fig = draw(plt, 
            scales(Color = (; palette = ["#0072BD", "#D95319", "#EDB120", "#7E2F8E"])),
            axis = (; limits = ((0, maximum(mp.car_agebar)), nothing)), 
            figure = (; size = (800, 600)))

    save(save_path, fig, px_per_unit = 3)
    
    return fig
end

"""
Plots stacked bar charts summarizing household demographic combinations possessing specific vehicle states.

Parameters:
- `pstrd_mat`: Matrix containing state distribution values post-trade.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.
- `save_path`: String defining the output filepath.
- `normalize`: Boolean triggering within-group percentage formatting.

Returns:
- `fig`: The generated Makie Figure object.
"""
function plot_holdings(pstrd_mat::Matrix{Float64}, mp::ModelParameter, mi::ModelIndex, save_path::String; normalize::Bool=true)
    
    label_cnsm = string.(mp.label_cnsmtype)
    label_car = string.(mp.label_cartype)
    
    df_plot = DataFrame(ConsumerType=String[], CarType=String[], Age=Int[], Share=Float64[])
    
    # Cycle explicit mappings establishing comprehensive demographic overlays
    for i in 1:mi.num_pstrd
        t = Int(mi.pstrd_index.type[i])
        a = Int(mi.pstrd_index.age[i])
        
        # Exclude the no-car state to analyze only car-owning households
        if t > 0 
            total_mass = sum(pstrd_mat[:, i])
            
            for tau in 1:mp.num_cnsm_type
                mass = pstrd_mat[tau, i]
                # Normalize counts to represent the fraction of households within the specific car group
                share = normalize ? (total_mass > 0 ? mass / total_mass : 0.0) : mass
                
                push!(df_plot, (label_cnsm[tau], label_car[t], a, share * 100.0))
            end
        end
    end
    
    set_aog_theme!()
    
    # Instantiate specific stack functions allocating multiple classes upon singular coordinate frames
    plt = data(df_plot) * mapping(
        :Age => "Age of car",
        :Share => normalize ? "Fraction of households in group (%)" : "Fraction of population (%)",
        color = :ConsumerType => sorter(label_cnsm) => "Household Type",
        stack = :ConsumerType => sorter(label_cnsm), 
        layout = :CarType => sorter(label_car)
    ) * visual(BarPlot)
    
    # Retrieve maximum age to configure the X-axis bounds establishing graphical limits
    max_age = maximum(mi.pstrd_index.age)
    
    fig = draw(plt, 
        scales(Color = (; palette = ["#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30", "#4DBEEE", "#A2142F", "#000000"]),
               Layout = (; palette = wrapped(cols = 2))), 
        facet = (; linkyaxes = :all, linkxaxes = :all),
        axis = (; xticks = 0:2:max_age, limits = ((-1, max_age + 1), nothing)),
        figure = (; size = (1200, 900))
    )
    
    save(save_path, fig, px_per_unit = 3)
    
    return fig
end

"""
Plots absolute density distributions detailing specific demographic compositions mapping the complete model landscape.

Parameters:
- `pstrd_mat`: Matrix containing state distribution values.
- `mp`: The ModelParameter struct.
- `mi`: The ModelIndex struct.
- `save_path`: String defining the output filepath.

Returns:
- `fig`: The generated Makie Figure object.
"""
function plot_post_trade_dist(pstrd_mat::Matrix{Float64}, mp::ModelParameter, mi::ModelIndex, save_path::String)
    
    label_cnsm = string.(mp.label_cnsmtype)
    label_car = string.(mp.label_cartype)
    
    df_plot = DataFrame(ConsumerType=String[], CarType=String[], Age=Int[], Share=Float64[])
    
    for i in 1:mi.num_pstrd
        t = Int(mi.pstrd_index.type[i])
        a = Int(mi.pstrd_index.age[i])
        
        # Frame targets restricting evaluations circumventing extreme tail anomalies
        if t > 0 && a <= 24
            for tau in 1:mp.num_cnsm_type
                mass = pstrd_mat[tau, i]
                # Scale explicitly determining true population magnitude representations
                push!(df_plot, (label_cnsm[tau], label_car[t], a, mass * 100.0))
            end
        end
    end
    
    set_aog_theme!()
    
    plt = data(df_plot) * mapping(
        :Age => "Age of car",
        :Share => "Fraction of population (%)",
        color = :ConsumerType => sorter(label_cnsm) => "Household Type",
        stack = :ConsumerType => sorter(label_cnsm), 
        layout = :CarType => sorter(label_car)
    ) * visual(BarPlot)
    
    max_age = 24
    
    # Establish panoramic rendering sequences distributing types dynamically 
    fig = draw(plt, 
        scales(Color = (; palette = ["#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30", "#4DBEEE", "#A2142F", "#000000"]),
               Layout = (; palette = wrapped(cols = 4))), 
        facet = (; linkyaxes = :all, linkxaxes = :all),
        axis = (; xticks = 0:4:max_age, limits = ((-1, max_age + 1), nothing)),
        figure = (; size = (1600, 400)) 
    )
    
    save(save_path, fig, px_per_unit = 3)
    
    return fig
end

"""
Plots shifting structural pricing outputs evaluated across independent counterfactual tax scenarios.

Parameters:
- `df_plot`: DataFrame detailing simulated scenario output sequences.
- `mp`: The ModelParameter struct.
- `save_path`: String defining the output filepath.

Returns:
- `fig`: The generated Makie Figure object.
"""
function plot_tax_simu_prices(df_plot::DataFrame, mp::ModelParameter, save_path::String)
    
    set_aog_theme!()
    
    scenarios = ["Baseline", "Naive, expected", "Naive, realized", "Sophisticated"]
    label_cartype = string.(mp.label_cartype)
    
    # Define mapping and visual elements separating independent policy variations
    plt = data(df_plot) * mapping(
        :Age => "Car age", 
        :Price => "Price (1000 DKK)",                        
        color = :Scenario => sorter(scenarios),               
        marker = :Scenario => sorter(scenarios),               
        layout = :CarType => sorter(label_cartype)         
    ) * visual(ScatterLines, linewidth = 2, markersize = 14) # Adjust marker size to ensure hollow markers are clearly visible               

    # Draw the figure replicating the original layout, markers, and color palettes characterizing classic MATLAB results
    fig = draw(plt, 
        scales(
            Color = (; palette = ["#0072BD", "#D95319", "#EDB120", "#7E2F8E"]), 
            Marker = (; palette = ['♢', '○', 'x', '□']),         
            Layout = (; palette = wrapped(cols = 2))
        ),                   
        facet = (; linkxaxes = :all), 
        axis = (; limits = ((0, maximum(mp.car_agebar)), nothing)), 
        figure = (; size = (1000, 800))
    )

    save(save_path, fig, px_per_unit = 3)
    
    return fig
end

"""
Reproduces the contour plot mapping revenue, CO2 emissions, and welfare across multi-dimensional policy interventions.

Parameters:
- `data`: The `Laffer3DData` object containing outcomes computed across policy grid combinations.
- `save_path`: String defining the output filepath.

Returns:
- `fig`: The generated Makie Figure object.
"""
function plot_laffer_contours(data::GraphData.Laffer3DData, save_path::String)
    println("\n[Plot] === Reproducing Figure 8 Contour Plot ===")
    
    fuel_x = data.fuel_multiplier_grid
    car_y = data.car_multiplier_grid
    num_x = length(fuel_x)
    num_y = length(car_y)
    
    # Extract specific target outcomes into 3D matrices serving contour interpolations
    Z_rev = zeros(Float64, num_x, num_y)
    Z_co2 = zeros(Float64, num_x, num_y)
    Z_wel_ex_co2 = zeros(Float64, num_x, num_y)
    Z_wel_total = zeros(Float64, num_x, num_y) 
    Z_wel_highco2 = zeros(Float64, num_x, num_y) 
    
    for ix in 1:num_x
        for iy in 1:num_y
            outs = data.outcomes_grid[ix, iy]
            Z_rev[ix, iy] = outs.total_revenue
            Z_co2[ix, iy] = outs.total_co2
            Z_wel_ex_co2[ix, iy] = outs.social_surplus_ex_co2
            Z_wel_total[ix, iy] = outs.social_surplus_total 
            Z_wel_highco2[ix, iy] = outs.social_surplus_total_highco2
        end
    end
    
    # Harvest static reference evaluations establishing primary target boundaries
    rev0 = data.res_base.outcomes.total_revenue
    co20 = data.res_base.outcomes.total_co2
    wel_ex_co20 = data.res_base.outcomes.social_surplus_ex_co2
    
    # Translate grid results deriving precise coordinate paths outlining constants
    # --- Revenue ---
    cls_rev = contours(fuel_x, car_y, Z_rev, [rev0])
    rev_coords_x, rev_coords_y = Float64[], Float64[]
    for c_level in levels(cls_rev) 
        for line in lines(c_level)
            xs, ys = coordinates(line)
            append!(rev_coords_x, xs)
            append!(rev_coords_y, ys)
        end
    end

    # --- CO2 ---
    cls_co2 = contours(fuel_x, car_y, Z_co2, [co20])
    co2_coords_x, co2_coords_y = Float64[], Float64[]
    for c_level in levels(cls_co2)
        for line in lines(c_level)
            xs, ys = coordinates(line)
            append!(co2_coords_x, xs)
            append!(co2_coords_y, ys)
        end
    end

    # --- Welfare excl. CO2 ---
    cls_wel = contours(fuel_x, car_y, Z_wel_ex_co2, [wel_ex_co20])
    wel_coords_x, wel_coords_y = Float64[], Float64[]
    for c_level in levels(cls_wel)
        for line in lines(c_level)
            xs, ys = coordinates(line)
            append!(wel_coords_x, xs)
            append!(wel_coords_y, ys)
        end
    end

    # Resolve positional extremum indicating optimal configuration values
    idx_rev = argmax(Z_rev)
    opt_rev_x, opt_rev_y = fuel_x[idx_rev[1]], car_y[idx_rev[2]]
    
    idx_wel = argmax(Z_wel_total)
    opt_wel_x, opt_wel_y = fuel_x[idx_wel[1]], car_y[idx_wel[2]]

    idx_wel250 = argmax(Z_wel_highco2)
    opt_wel250_x, opt_wel250_y = fuel_x[idx_wel250[1]], car_y[idx_wel250[2]]

    # Initialize master plotting object
    fig = Figure(size = (800, 600))
    ax = Axis(fig[1, 1], 
              xlabel = "Fuel tax (relative to baseline)", 
              ylabel = "Registration tax (relative to baseline)",
              limits = (0.0, 3.0, 0.0, 1.5))
              
    # Define the polygon logic for the green win-win region based on tax revenue and CO2 bounds
    if !isempty(rev_coords_x) && !isempty(co2_coords_x)
        # Filter and sort coordinates to accurately construct the win-win polygon
        rev_pts = sort(collect(zip(rev_coords_x[rev_coords_x .>= 1.0], rev_coords_y[rev_coords_x .>= 1.0])), by = x -> x[1])
        co2_pts = sort(collect(zip(co2_coords_x[co2_coords_x .>= 1.0], co2_coords_y[co2_coords_x .>= 1.0])), by = x -> x[1])
        
        # Stitch the polygon boundaries originating from the baseline coordinates
        poly_x = vcat([1.0], first.(rev_pts), reverse(first.(co2_pts)))
        poly_y = vcat([1.0], last.(rev_pts), reverse(last.(co2_pts)))
        
        if length(poly_x) > 2
             poly!(ax, Point2f.(zip(poly_x, poly_y)), color = (:lightgreen, 0.5), label="Reduced CO2, higher tax revenue")
        end
    end

    # Plot the three primary level curves mapping policy equivalence frameworks
    lines!(ax, rev_coords_x, rev_coords_y, color = :gold, linewidth = 2.5, label = "Tax revenue constant")
    lines!(ax, co2_coords_x, co2_coords_y, color = :red, linewidth = 2.5, label = "CO2 emissions constant")
    lines!(ax, wel_coords_x, wel_coords_y, color = :blue, linewidth = 2.5, label = "Social welfare (excl. CO2) constant")

    # Plot extreme points and corresponding text labels with pixel offsets guaranteeing legibility
    scatter!(ax, [1.0], [1.0], color = :red, markersize = 10, label="Baseline")
    text!(ax, [1.0], [1.0], text = ["Baseline"], align = (:left, :bottom), offset = (6, 6))

    scatter!(ax, [opt_rev_x], [opt_rev_y], color = :red, markersize = 10)
    text!(ax, [opt_rev_x], [opt_rev_y], text = ["Revenue max"], align = (:right, :bottom), offset = (-6, 6))

    # Plot welfare maximums with specific text alignment to prevent bounds clipping at extreme edges
    scatter!(ax, [opt_wel_x], [opt_wel_y], color = :red, markersize = 10)
    text!(ax, [opt_wel_x], [opt_wel_y], text = ["Welf. max at 50\$/ton"], 
          align = (:center, :bottom), offset = (0, 10))

    scatter!(ax, [opt_wel250_x], [opt_wel250_y], color = :red, markersize = 10)
    text!(ax, [opt_wel250_x], [opt_wel250_y], text = ["Welf. max at 250\$/ton"], 
          align = (:center, :bottom), offset = (0, 10))
          
    # Finalize visual properties registering explicit keys
    axislegend(ax, position = :rt)

    save(save_path, fig, px_per_unit=3)
    
    return fig
end

end