using LinearAlgebra, Plots, LaTeXStrings, SparseArrays, Arpack, IterativeSolvers
include("../src/Utils.jl")
include("../src/rtr_optimization.jl")

nthreads = 64
BLAS.set_num_threads(nthreads)
N_problems = 20
n = 20000
r = 10
J = [zeros(r,r) -I(r); I(r) zeros(r,r)]
sparse = true
tf = zeros(N_problems)
tg = zeros(N_problems)
tfbar = zeros(N_problems)
tlobpcg = zeros(N_problems)
teigs = zeros(N_problems)
ε = 1e-4
for ith_problem ∈ 1:N_problems
    if sparse
        Ω = sprandn(n, n, 10/n) #randn(n, n)
    else
        Ω = randn(n, n)
    end
    Ω = (Ω - Ω') / 2
    V₀ = Matrix(qr(randn(n, 2r)).Q)
    tf[ith_problem] = @elapsed riemannian_trust_region_grad(Ω, copy(V₀), f!, gradf!, Hessf!; ε = ε)
    tg[ith_problem] = @elapsed riemannian_trust_region_grad(Ω, copy(V₀), g!, gradg!, Hessg!; ε = ε)
    tfbar[ith_problem] = @elapsed riemannian_trust_region_grad(Ω, copy(V₀), f!, gradf!, HessfSt!; ε = ε)
    tlobpcg[ith_problem] = @elapsed lobpcg(1im * Ω, true, r)
    teigs[ith_problem] = @elapsed eigs(copy(Hermitian(1im * Ω)); nev = 2r)
    println("Problem " * string(ith_problem) * " done.")
end

perf_f = [0.0; cumsum(sort!(tf))]
perf_g = [0.0; cumsum(sort!(tg))]
perf_fbar = [0.0; cumsum(sort!(tfbar))]
perf_lobpcg = [0.0; cumsum(sort!(tlobpcg))]
perf_eigs = [0.0; cumsum(sort!(teigs))]
yaxis =  100 * LinRange(0, 1, N_problems + 1)

Pperf = plot(legend_font_pointsize=10, framestyle =:box, fontfamily = "Computer Modern", legendfontfamily = "Computer Modern", titlefontfamily = "Computer Modern", guidefontfamily = "Computer Modern", tickfontfamily = "Computer Modern", legendfontsize = 12, titlefontsize = 12, guidefontsize = 14, tickfontsize = 12, labelfontsize = 14, legend=:bottomright)

plot!(perf_f, yaxis, label="RTR-tCG on " * L"\mathrm{St/OSp}(n,2r)", linewidth=2, linestyle = :solid)
plot!(perf_fbar, yaxis, label="RTR-tCG on " * L"\mathrm{St}(n,2r)", linewidth=2, linestyle = :dash)
plot!(perf_g, yaxis, label="RTR-tCG on " * L"\mathrm{Gr}(n,2r)", linewidth=2, linestyle = :dashdot)
plot!(perf_lobpcg, yaxis, label="LOBPCG on " * L"\mathrm{i}\Omega", linewidth=2, linestyle = :dashdotdot)
plot!(perf_eigs, yaxis, label="Eigs on " * L"\mathrm{i}\Omega", linewidth=2, linestyle = :dot)

xlabel!("Time [s]")
ylabel!("Fraction of problems solved (%)")

if sparse
    title!(L"(n,2r) = (" * string(n) * "," * string(2r) * ")" * " with sparse matrix " *  L"$\Omega$")
    savefig(Pperf, "./figures/second_order_performance_" * string(n) * "_" * string(2r) * "_sparse_" * string(N_problems) *"_" * string(nthreads) * "_espsilon" * string(ε) * ".svg")
else
    title!(L"(n,2r) = (" * string(n) * "," * string(2r) * ")" * " with dense matrix " *  L"$\Omega$")
    savefig(Pperf, "./figures/second_order_performance_" * string(n) * "_" * string(2r) * "_dense_" * string(N_problems)* "_" * string(nthreads) * "_epsilon" * string(ε) * ".svg")
end
display(Pperf)
