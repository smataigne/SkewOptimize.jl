using LinearAlgebra, SkewLinearAlgebra, Plots, LaTeXStrings
include("../src/Utils.jl")
include("../src/rtr_optimization.jl")

n = 1000
r = 30
J = [zeros(r,r) -I(r); I(r) zeros(r,r)]
Ω = randn(n, n)
Ω = (Ω - Ω')/2
fopt = -sum(sort(abs.(eigvals(Ω)), rev = true)[1:2r])/2
lanczos_starting_point(Ω, r)
t_init_rand = @elapsed rand_V₀ = Matrix(qr(randn(n, 2r)).Q)
t_init_lanczos = @elapsed lanczos_V₀ = lanczos_starting_point(Ω, r)

tf_rand = @elapsed Vf_rand, f_values_rand = riemannian_trust_region(Ω, copy(rand_V₀), f!, gradf!, Hessf!)
tSt_rand = @elapsed VSt_rand, St_values_rand = riemannian_trust_region(Ω, copy(rand_V₀), f!, gradf!, HessfSt!)
tg_rand = @elapsed Vg_rand, g_values_rand = riemannian_trust_region(Ω, copy(rand_V₀), g!, gradg!, Hessg!)

tf_lanczos = @elapsed Vf_lanczos, f_values_lanczos = riemannian_trust_region(Ω, copy(lanczos_V₀), f!, gradf!, Hessf!)
tSt_lanczos = @elapsed VSt_lanczos, St_values_lanczos = riemannian_trust_region(Ω, copy(lanczos_V₀), f!, gradf!, HessfSt!)
tg_lanczos = @elapsed Vg_lanczos, g_values_lanczos = riemannian_trust_region(Ω, copy(lanczos_V₀), g!, gradg!, Hessg!)


P = plot(legend = :topright, framestyle =:box, fontfamily = "Computer Modern", legendfontfamily = "Computer Modern", titlefontfamily = "Computer Modern", guidefontfamily = "Computer Modern", tickfontfamily = "Computer Modern", legendfontsize = 12, titlefontsize = 12, guidefontsize = 14, tickfontsize = 12, labelfontsize = 14, yticks = [1e-16, 1e-12, 1e-8, 1e-4, 1e0], yscale = :log10)
plot!(LinRange(t_init_rand, tf_rand+ t_init_rand, length(f_values_rand)), f_values_rand, label = "RTR-tCG for " * L"$f$"* " on " * L"$\mathrm{GrOSp}(n,2r)$", linewidth = 2, linestyle = :solid, marker =:circle)
plot!(LinRange(t_init_rand, tSt_rand + t_init_rand, length(St_values_rand)), St_values_rand, label = "RTR-tCG for " * L"$\overline{f}$" * " on " * L"$\mathrm{St}(n,2r)$", linewidth = 2, linestyle = :dash, marker =:star)
plot!(LinRange(t_init_rand, tg_rand + t_init_rand, length(g_values_rand)), g_values_rand, label = "RTR-tCG for " * L"$g$"  * " on " * L"$\mathrm{Gr}(n,2r)$", linewidth = 2, linestyle = :dashdot, marker = :diamond)
xlabel!("Time [s]")
ylabel!("Relative function value")
title!(L"(n,2r) = (" * string(n) * "," * string(2r) * ")" * " with random initialization")
ylims!(1e-16, 1e2)
xlims!(-0.03, 1.02*maximum([tf_rand, tSt_rand, tg_rand]) + t_init_rand)
savefig(P, "./figures/RTR_tCG_polar_time_"*string(n)*"_"*string(2r)*"_random.pdf")
display(P)
P = plot(legend = :topright, framestyle =:box, fontfamily = "Computer Modern", legendfontfamily = "Computer Modern", titlefontfamily = "Computer Modern", guidefontfamily = "Computer Modern", tickfontfamily = "Computer Modern", legendfontsize = 12, titlefontsize = 12, guidefontsize = 14, tickfontsize = 12, labelfontsize = 14, yticks = [1e-16, 1e-12, 1e-8, 1e-4, 1e0], yscale = :log10)
plot!(LinRange(t_init_lanczos, tf_lanczos+ t_init_lanczos, length(f_values_lanczos)), f_values_lanczos, label = "RTR-tCG for " * L"$f$"* " on " * L"$\mathrm{GrOSp}(n,2r)$", linewidth = 2, linestyle = :solid, marker =:circle)
plot!(LinRange(t_init_lanczos, tSt_lanczos + t_init_lanczos, length(St_values_lanczos)), St_values_lanczos, label = "RTR-tCG for " * L"$\overline{f}$" * " on " * L"$\mathrm{St}(n,2r)$", linewidth = 2, linestyle = :dash, marker =:star)
plot!(LinRange(t_init_lanczos, tg_lanczos + t_init_lanczos, length(g_values_lanczos)), g_values_lanczos, label = "RTR-tCG for " * L"$g$"  * " on " * L"$\mathrm{Gr}(n,2r)$", linewidth = 2, linestyle = :dashdot, marker = :diamond)
xlabel!("Time [s]")
ylabel!("Relative function value")
title!(L"(n,2r) = (" * string(n) * "," * string(2r) * ")" * " with Lanczos initialization")
ylims!(1e-16, 1e2)
xlims!(-0.03, 1.02*maximum([tf_lanczos, tSt_lanczos, tg_lanczos]) + t_init_lanczos)
savefig(P, "./figures/RTR_tCG_polar_time_"*string(n)*"_"*string(2r)*"_lanczos.pdf")
display(P)
