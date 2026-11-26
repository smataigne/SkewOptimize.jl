using LinearAlgebra, Plots, LaTeXStrings, SparseArrays
include("../src/Utils.jl")
include("../src/first_order_optimization.jl")
include("../src/conjugate_gradient_optimization.jl")

BLAS.set_num_threads(64)
N_problems = 10
n = 4000
r = 20
J = [zeros(r,r) -I(r); I(r) zeros(r,r)]
sparse = false
ε = 1e-4
max_iter = 5000

tf = zeros(N_problems)
tg = zeros(N_problems)
tf_cg = zeros(N_problems)
tSt_cg = zeros(N_problems)
tg_cg = zeros(N_problems)
tp = zeros(N_problems)
fopt = 1.0
for ith_problem ∈ 1:N_problems
    global fopt
    if sparse
        Ω = sprandn(n, n, 10/n)
        Ω = (Ω - Ω') / 2
        fopt = 1.0
    else
        Ω = randn(n, n)
        Ω = (Ω - Ω') / 2
        fopt = -sum(sort(abs.(eigvals(Ω)), rev = true)[1:2r])/2
    end
    trand = @elapsed V₀ = Matrix(qr(randn(n, 2r)).Q)
    tlanczos = @elapsed Vlanczos = lanczos_starting_point(Ω, r)
    
    tf[ith_problem] = trand + @elapsed armijo_rgd_optimize(Ω, V₀, f!, gradf!, retract!; max_iter=max_iter, ε=ε)
    tg[ith_problem] = trand + @elapsed armijo_rgd_optimize(Ω, V₀, g!, gradg!, retract!; max_iter=max_iter, ε=ε)
    
    tf_cg[ith_problem] = trand + @elapsed conjugate_gradients(Ω, V₀, f!, gradf!, retract!, Proj!; ε=ε, max_iter=max_iter)
    tSt_cg[ith_problem] = trand + @elapsed conjugate_gradients(Ω, V₀, f!, gradf!, retract!, ProjSt!; ε=ε, max_iter=max_iter)
    tg_cg[ith_problem] = trand + @elapsed conjugate_gradients(Ω, V₀, g!, gradg!, retract!, ProjGr!; ε=ε, max_iter=max_iter)
    
    #tp[ith_problem] = tlanczos + @elapsed block_power_method(Ω, Vlanczos; max_iter=max_iter*20, ε=ε, fval = false)
    println("Problem $ith_problem completed.")
end

perf_f = [0.0; cumsum(sort!(tf))]
perf_g = [0.0; cumsum(sort!(tg))]
perf_f_cg = [0.0; cumsum(sort!(tf_cg))]
perf_St_cg = [0.0; cumsum(sort!(tSt_cg))]
perf_g_cg = [0.0; cumsum(sort!(tg_cg))]
perf_p = [0.0; cumsum(sort!(tp))]
yaxis =  100 * LinRange(0, 1, N_problems + 1)

Pperf = plot(legend_font_pointsize=10, framestyle =:box, fontfamily = "Computer Modern", legendfontfamily = "Computer Modern", titlefontfamily = "Computer Modern", guidefontfamily = "Computer Modern", tickfontfamily = "Computer Modern", legendfontsize = 12, titlefontsize = 12, guidefontsize = 14, tickfontsize = 12, labelfontsize = 14, legend = :bottomright)

plot!(perf_f, yaxis, label = "RGD on " * L"\mathrm{GrOSp}(n,2r)", linewidth=2, linestyle = :solid)
plot!(perf_g, yaxis, label = "RGD on " * L"\mathrm{Gr}(n,2r)", linewidth=2, linestyle = :dash)
plot!(perf_f_cg, yaxis, label = "NCG on " * L"\mathrm{GrOSp}(n,2r)", linewidth=2, linestyle = :solid)
plot!(perf_St_cg, yaxis, label = "NCG on " * L"\mathrm{St}(n,2r)", linewidth=2, linestyle = :dash)
plot!(perf_g_cg, yaxis, label = "NCG on " * L"\mathrm{Gr}(n,2r)", linewidth=2, linestyle = :dashdot)
plot!(perf_p, yaxis, label = "Block Power Method", linewidth=2, linestyle = :dashdotdot)
xlabel!("Time [s]")
xlims!(0, 3 * minimum([perf_f[end], perf_g[end], perf_f_cg[end], perf_St_cg[end], perf_g_cg[end]]))
ylabel!("Fraction of problems solved (%)")
if sparse
    title!(L"(n,2r) = (" * string(n) * ", " * string(2r) * ")" * " with sparse matrix " * L"\Omega")
    savefig(Pperf, "./figures/first_order_performance_" * string(n) * "_" * string(2r) * "_sparse_" * string(N_problems) * "_" * string(nthreads) * ".svg")
else
    title!(L"(n,2r) = (" * string(n) * ", " * string(2r) * ")" * " with dense matrix " * L"\Omega")
    savefig(Pperf, "./figures/first_order_performance_" * string(n) * "_" * string(2r) * "_dense_" * string(N_problems) * "_" * string(nthreads) * ".svg")
end
display(Pperf)
