module Plot

using DataFrames, CairoMakie, AlgebraOfGraphics
using ModelParameters

function plot_fit_market_shares(mrkshr_mod::Matrix{Float64}, mrkshr_data::Matrix{Float64}, mp::ModelParameter, save_path::String)

    # Convert model labels to string arrays and append "No car" to car types
    label_cartype = vcat(string.(mp.label_cartype), ["No car"])
    label_cnsmtype = string.(mp.label_cnsmtype)
    
    # Get matrix dimensions
    num_tau, num_cars = size(mrkshr_mod)

    # Initialize an empty DataFrame
    df_plot = DataFrame(ConsumerType = String[], CarType = String[], Source = String[], Share = Float64[])
    
    # Populate the DataFrame with model and data market shares
    for tau in 1:num_tau
        for c in 1:num_cars
            push!(df_plot, (label_cnsmtype[tau], label_cartype[c], "Model", mrkshr_mod[tau, c] * 100.0))
            push!(df_plot, (label_cnsmtype[tau], label_cartype[c], "Data", mrkshr_data[tau, c] * 100.0))
        end
    end

    # Set the AlgebraOfGraphics theme
    set_aog_theme!()
    
    # Define mapping and visual elements
    plt = data(df_plot) * mapping(
              :CarType => sorter(label_cartype), 
              :Share => "Market Share (%)",                    
              color = :Source => sorter(["Data", "Model"]),               
              dodge = :Source => sorter(["Data", "Model"]),               
              layout = :ConsumerType => sorter(label_cnsmtype)         
          ) * visual(BarPlot)                  

    # Draw the figure
    fig = draw(plt, 
               scales(Color = (; palette = ["#0072BD", "#D95319"]),
                      Layout = (; palette = wrapped(cols = 4))),
               facet = (; linkyaxes = :all), 
               axis = (; xticklabelrotation = pi/4), 
               figure = (; size = (1200, 600)))

    # Save the figure as a PNG file
    save(save_path, fig, px_per_unit = 3)
    
    return fig
end


function plot_market_shares_agg(mrkshr_mod::Matrix{Float64}, mrkshr_data::Matrix{Float64}, mp::ModelParameter, save_path::String)
    # Aggregate market shares across all consumer types by summing over rows
    agg_mod = vec(sum(mrkshr_mod, dims=1))
    agg_data = vec(sum(mrkshr_data, dims=1))
    
    # Define car type labels including the outside option
    label_cartype = vcat(string.(mp.label_cartype), ["No car"])
    num_cars = length(label_cartype)

    # Initialize an empty DataFrame for the aggregated data
    df_plot = DataFrame(CarType = String[], Source = String[], Share = Float64[])
    
    # Populate the DataFrame with aggregated market shares converted to percentages
    for c in 1:num_cars
        push!(df_plot, (label_cartype[c], "Model", agg_mod[c] * 100.0))
        push!(df_plot, (label_cartype[c], "Data", agg_data[c] * 100.0))
    end

    # Set the AlgebraOfGraphics theme
    set_aog_theme!()
    
    # Define mapping and visual elements without the layout facet
    plt = data(df_plot) * mapping(
              :CarType => sorter(label_cartype), 
              :Share,                        
              color = :Source => sorter(["Data", "Model"]),               
              dodge = :Source => sorter(["Data", "Model"])
          ) * visual(BarPlot)                  

    # Draw the figure
    fig = draw(plt, 
               scales(Color = (; palette = ["#0072BD", "#D95319"])),
               axis = (; title = "Aggregated Market Shares", ylabel = "Market share (%)"))

    # Save the figure as a PNG file
    save(save_path, fig, px_per_unit = 3)
    
    return fig
end


function plot_market_shares_45(mrkshr_mod::Matrix{Float64}, mrkshr_data::Matrix{Float64}, mp::ModelParameter, save_path::String)
    
    # Convert model labels to string arrays and append "No car" to car types
    label_cartype = vcat(string.(mp.label_cartype), ["No car"])
    label_cnsmtype = string.(mp.label_cnsmtype)
    
    # Get matrix dimensions
    num_tau, num_cars = size(mrkshr_mod)

    # Initialize an empty DataFrame
    df_plot = DataFrame(ConsumerType = String[], CarType = String[], ActualShare = Float64[], PredictedShare = Float64[])
    
    # Populate the DataFrame with actual and predicted market shares
    for tau in 1:num_tau
        for c in 1:num_cars
            push!(df_plot, (label_cnsmtype[tau], label_cartype[c], mrkshr_data[tau, c] * 100.0, mrkshr_mod[tau, c] * 100.0))
        end
    end

    # Calculate the maximum value to ensure both axes scale identically
    max_share = max(maximum(df_plot.ActualShare), maximum(df_plot.PredictedShare))
    axis_limit = max_share * 1.05

    # Set the AlgebraOfGraphics theme
    set_aog_theme!()
    
    # Define mapping and visual elements for a scatter plot
    plt = data(df_plot) * mapping(
              :ActualShare => "Actual market share (%)",
              :PredictedShare => "Predicted market share (%)",
              color = :CarType => sorter(label_cartype)
          ) * visual(Scatter, markersize = 12)

    # Draw the figure with a square aspect ratio and original MATLAB color palette
    fig = draw(plt, 
               scales(Color = (; palette = ["#EDB120", "#77AC30", "black", "green", "red", "#0072BD", "#77AC30", "#4DBEEE", "#A2142F"])),
               axis = (; aspect = 1, limits = (0, axis_limit, 0, axis_limit)),
               figure = (; size = (800, 800)))

    # Add a 45-degree dashed reference line to the generated axis
    ablines!(fig.grid[1, 1].axis, 0, 1, color = :black, linestyle = :dash, linewidth = 2)

    # Save the figure as a PNG file
    save(save_path, fig, px_per_unit = 3)
    
    return fig
end


function plot_fit_purchases(purch_mat_mod::Matrix{Float64}, purch_mat_data::Matrix{Float64}, mp::ModelParameter, save_path::String)
    
    # Convert model labels to string arrays
    label_cartype = string.(mp.label_cartype)
    num_cars = length(label_cartype)
    
    # Get maximum age dimensions
    max_age_mod = size(purch_mat_mod, 1)
    max_age_data = size(purch_mat_data, 1)

    # 1. Build Data block blazing fast using column vectors
    df_data = DataFrame(
        CarType     = repeat(label_cartype, inner = max_age_data),
        Age         = repeat(0:(max_age_data - 1), outer = num_cars),
        Source      = fill("Data", max_age_data * num_cars),
        Probability = vec(purch_mat_data) .* 100.0
    )

    # 2. Build Model block blazing fast using column vectors
    df_mod = DataFrame(
        CarType     = repeat(label_cartype, inner = max_age_mod),
        Age         = repeat(0:(max_age_mod - 1), outer = num_cars),
        Source      = fill("Model", max_age_mod * num_cars),
        Probability = vec(purch_mat_mod) .* 100.0
    )

    # 3. Vertically concatenate the two tables
    df_plot = vcat(df_data, df_mod)

    # Set the AlgebraOfGraphics theme
    set_aog_theme!()
    
    # Define mapping and visual elements
    plt = data(df_plot) * mapping(
              :Age => "Age of purchased car", 
              :Probability => "Choice probability (%)",                        
              color = :Source => sorter(["Data", "Model"]),               
              dodge = :Source => sorter(["Data", "Model"]),               
              layout = :CarType => sorter(label_cartype)         
          ) * visual(BarPlot)                  

    # Draw the figure with a 2x2 grid layout and matching MATLAB axis limits
    fig = draw(plt, 
               scales(Color = (; palette = ["#0072BD", "#D95319"]),
                      Layout = (; palette = wrapped(cols = 2))),
               facet = (; linkyaxes = :all), 
               axis = (; limits = ((-1, 22), nothing)), 
               figure = (; size = (1000, 800)))

    # Save the figure as a PNG file
    save(save_path, fig, px_per_unit = 3)
    
    return fig
end


function plot_fit_keep(keep_mat_mod::Matrix{Float64}, keep_mat_data::Matrix{Float64}, mp::ModelParameter, save_path::String)
    
    # Convert model labels to string arrays
    label_cartype = string.(mp.label_cartype)
    num_cars = length(label_cartype)
    
    # Get maximum age dimensions
    max_age_mod = size(keep_mat_mod, 1)
    max_age_data = size(keep_mat_data, 1)

    # 1. Build Data block blazing fast using column vectors
    df_data = DataFrame(
        CarType     = repeat(label_cartype, inner = max_age_data),
        Age         = repeat(1:max_age_data, outer = num_cars), # Row index strictly maps to age 1, 2...
        Source      = fill("Data", max_age_data * num_cars),
        Probability = vec(keep_mat_data) .* 100.0
    )

    # 2. Build Model block blazing fast using column vectors
    df_mod = DataFrame(
        CarType     = repeat(label_cartype, inner = max_age_mod),
        Age         = repeat(1:max_age_mod, outer = num_cars),
        Source      = fill("Model", max_age_mod * num_cars),
        Probability = vec(keep_mat_mod) .* 100.0
    )

    # 3. Vertically concatenate the two tables and drop NaNs (unobserved/invalid ages)
    df_plot = vcat(df_data, df_mod)
    filter!(:Probability => x -> !isnan(x), df_plot)

    # Set the AlgebraOfGraphics theme
    set_aog_theme!()
    
    # Define mapping and visual elements
    # Use ScatterLines to draw lines with markers ('-o' in MATLAB)
    plt = data(df_plot) * mapping(
              :Age => "Age of car", 
              :Probability => "Keep probability (%)",                        
              color = :Source => sorter(["Data", "Model"]),               
              marker = :Source => sorter(["Data", "Model"]),               
              layout = :CarType => sorter(label_cartype)         
          ) * visual(ScatterLines, linewidth = 2, markersize = 12)                  

    # Draw the figure with a 2x2 grid layout and matching MATLAB axis limits
    fig = draw(plt, 
               scales(Color = (; palette = ["#0072BD", "#D95319"]),
                      Marker = (; palette = [:circle, :cross]),
                      Layout = (; palette = wrapped(cols = 2))),
               facet = (; linkyaxes = :all, linkxaxes = :all), 
               axis = (; limits = ((0, 21), (40, 100))), # Matching exactly axis([0 abarmax 40 100])
               figure = (; size = (1000, 800)))

    # Save the figure as a PNG file
    save(save_path, fig, px_per_unit = 3)
    
    return fig
end


function plot_fit_keep(keep_mat_mod::Matrix{Float64}, keep_mat_data::Matrix{Float64}, mp::ModelParameter, save_path::String)
    
    # Convert model labels to string arrays
    label_cartype = string.(mp.label_cartype)
    num_cars = length(label_cartype)
    
    # Get maximum age dimensions
    max_age_mod = size(keep_mat_mod, 1)
    max_age_data = size(keep_mat_data, 1)

    # 1. Build Data block blazing fast using column vectors
    df_data = DataFrame(
        CarType     = repeat(label_cartype, inner = max_age_data),
        Age         = repeat(1:max_age_data, outer = num_cars), # Row index strictly maps to age 1, 2...
        Source      = fill("Data", max_age_data * num_cars),
        Probability = vec(keep_mat_data) .* 100.0
    )

    # 2. Build Model block blazing fast using column vectors
    df_mod = DataFrame(
        CarType     = repeat(label_cartype, inner = max_age_mod),
        Age         = repeat(1:max_age_mod, outer = num_cars),
        Source      = fill("Model", max_age_mod * num_cars),
        Probability = vec(keep_mat_mod) .* 100.0
    )

    # 3. Vertically concatenate the two tables and drop NaNs (unobserved/invalid ages)
    df_plot = vcat(df_data, df_mod)
    filter!(:Probability => x -> !isnan(x), df_plot)

    # Set the AlgebraOfGraphics theme
    set_aog_theme!()
    
    # Define mapping and visual elements
    # Use ScatterLines to draw lines with markers ('-o' in MATLAB)
    plt = data(df_plot) * mapping(
              :Age => "Age of car", 
              :Probability => "Keep probability (%)",                        
              color = :Source => sorter(["Data", "Model"]),               
              marker = :Source => sorter(["Data", "Model"]),               
              layout = :CarType => sorter(label_cartype)         
          ) * visual(ScatterLines, linewidth = 2, markersize = 12)                  

    # Draw the figure with a 2x2 grid layout and matching MATLAB axis limits
    fig = draw(plt, 
               scales(Color = (; palette = ["#0072BD", "#D95319"]),
                      Marker = (; palette = [:circle, :cross]),
                      Layout = (; palette = wrapped(cols = 2))),
               facet = (; linkyaxes = :all, linkxaxes = :all), 
               axis = (; limits = ((0, 21), (40, 100))), # Matching exactly axis([0 abarmax 40 100])
               figure = (; size = (1000, 800)))

    # Save the figure as a PNG file
    save(save_path, fig, px_per_unit = 3)
    
    return fig
end


function plot_fit_scrap(scrap_mat_mod::Matrix{Float64}, scrap_mat_data::Matrix{Float64}, mp::ModelParameter, save_path::String)
    
    # Convert model labels to string arrays
    label_cartype = string.(mp.label_cartype)
    num_cars = length(label_cartype)
    
    # Get maximum age dimensions
    max_age_mod = size(scrap_mat_mod, 1)
    max_age_data = size(scrap_mat_data, 1)

    # 1. Build Data block fast using column vectors
    df_data = DataFrame(
        CarType     = repeat(label_cartype, inner = max_age_data),
        Age         = repeat(1:max_age_data, outer = num_cars),
        Source      = fill("Data", max_age_data * num_cars),
        Probability = vec(scrap_mat_data) .* 100.0
    )

    # 2. Build Model block fast using column vectors
    df_mod = DataFrame(
        CarType     = repeat(label_cartype, inner = max_age_mod),
        Age         = repeat(1:max_age_mod, outer = num_cars),
        Source      = fill("Model", max_age_mod * num_cars),
        Probability = vec(scrap_mat_mod) .* 100.0
    )

    # 3. Vertically concatenate the two tables and drop NaNs (unobserved/invalid ages)
    df_plot = vcat(df_data, df_mod)
    filter!(:Probability => x -> !isnan(x), df_plot)

    # Set the AlgebraOfGraphics theme
    set_aog_theme!()
    
    # Define mapping and visual elements
    plt = data(df_plot) * mapping(
              :Age => "Age of car", 
              :Probability => "Scrap prob. (%)",                        
              color = :Source => sorter(["Data", "Model"]),               
              marker = :Source => sorter(["Data", "Model"]),               
              layout = :CarType => sorter(label_cartype)         
          ) * visual(ScatterLines, linewidth = 2, markersize = 12)                  

    # Draw the figure with a 2x2 grid layout and matching MATLAB axis limits
    fig = draw(plt, 
               scales(Color = (; palette = ["#0072BD", "#D95319"]),
                      Marker = (; palette = [:circle, :cross]),
                      Layout = (; palette = wrapped(cols = 2))),
               facet = (; linkyaxes = :all, linkxaxes = :all), 
               axis = (; limits = ((0, 21), (0, 40))), # Matching exactly axis([0 abarmax 0 40])
               figure = (; size = (1000, 800)))

    # Save the figure as a PNG file
    save(save_path, fig, px_per_unit = 3)
    
    return fig
end


end