using LinearAlgebra, SkewLinearAlgebra, Plots, LaTeXStrings, SparseArrays
include("../src/Utils.jl")
include("../src/rtr_optimization.jl")
#=
nthreads = 64
BLAS.set_num_threads(nthreads)
n = 10000
r = 20
J = [zeros(r,r) -I(r); I(r) zeros(r,r)]
sparse = true
if sparse
    Ω = sprandn(n, n, 10/n)
    Ω = (Ω - Ω') / 2
else
    Ω = randn(n, n)
    Ω = (Ω - Ω') / 2
end
fopt = -sum(sort(abs.(eigvals(Hermitian(1im * Matrix(Ω)))), rev = true)[1:2r])/2

t_init_rand = @elapsed rand_V₀ = Matrix(qr(randn(n, 2r)).Q)

tf_rand = @elapsed Vf_rand, f_values_rand = riemannian_trust_region(Ω, copy(rand_V₀), f!, gradf!, Hessf!)
tSt_rand = @elapsed VSt_rand, St_values_rand = riemannian_trust_region(Ω, copy(rand_V₀), f!, gradf!, HessfSt!)
tg_rand = @elapsed Vg_rand, g_values_rand = riemannian_trust_region(Ω, copy(rand_V₀), g!, gradg!, Hessg!)
=#

P = plot(legend = :topright, framestyle =:box, fontfamily = "Computer Modern", legendfontfamily = "Computer Modern", titlefontfamily = "Computer Modern", guidefontfamily = "Computer Modern", tickfontfamily = "Computer Modern", legendfontsize = 12, titlefontsize = 12, guidefontsize = 14, tickfontsize = 12, labelfontsize = 14, yticks = [1e-16, 1e-12, 1e-8, 1e-4, 1e0], yscale = :log10)
plot!(LinRange(t_init_rand, tf_rand+ t_init_rand, length(f_values_rand)), f_values_rand, label = "RTR-tCG on " * L"$\mathrm{GrOSp}(n,2r)$", linewidth = 2, linestyle = :solid, marker =:circle)
plot!(LinRange(t_init_rand, tSt_rand + t_init_rand, length(St_values_rand)), St_values_rand, label = "RTR-tCG on " * L"$\mathrm{St}(n,2r)$", linewidth = 2, linestyle = :dash, marker =:star)
plot!(LinRange(t_init_rand, tg_rand + t_init_rand, length(g_values_rand)), g_values_rand, label = "RTR-tCG on " * L"$\mathrm{Gr}(n,2r)$", linewidth = 2, linestyle = :dashdot, marker = :diamond)
xlabel!("Time [s]")
ylabel!("Relative function value")
title!(L"(n,2r) = (" * string(n) * "," * string(2r) * ")" * " with random initialization")
ylims!(1e-16, 1e2)
xlims!(-0.03, 1.02*maximum([tf_rand, tSt_rand, tg_rand]) + t_init_rand)
if sparse
    title!(L"(n,2r) = (" * string(n) * "," * string(2r) * ")" * " with and sparse matrix " * L"$\Omega$")
    savefig(P, "./figures/RTR_tCG_polar_time_"*string(n)*"_"*string(2r)*"_sparse_nthreads_"*string(nthreads)*".pdf")
else
    title!(L"(n,2r) = (" * string(n) * "," * string(2r) * ")" * " with and dense matrix " * L"$\Omega$")
    savefig(P, "./figures/RTR_tCG_polar_time_"*string(n)*"_"*string(2r)*"_dense_nthreads_"*string(nthreads)*".pdf")
end

display(P)
