using LinearAlgebra, Plots, LaTeXStrings
include("../src/Utils.jl")
include("../src/first_order_optimization.jl")
include("../src/conjugate_gradient_optimization.jl")

BLAS.set_num_threads(64)
n = 10000
r = 10
J = [zeros(r,r) -I(r); I(r) zeros(r,r)]
Ω = randn(n, n)
Ω = (Ω - Ω') / 2
fopt = -sum(sort(abs.(eigvals(Ω)), rev = true)[1:2r])/2
ε = 1e-4
max_iter = 5000; ylow= 1e-6; yhigh=1e0
for k ∈ 1:2
    if k == 1
        V₀ = Matrix(qr(randn(n, 2r)).Q)
    else
        V₀ = lanczos_starting_point(Ω, r)
    end
    tf = @elapsed Vf, f_values = armijo_rgd_optimize(Ω, V₀, f!, gradf!, retract!; max_iter=max_iter, ε=ε)
    tg = @elapsed Vg, g_values = armijo_rgd_optimize(Ω, V₀, g!, gradg!, retract!; max_iter=max_iter, ε=ε)
    
    tf_cg = @elapsed Vf_cg, f_values_cg = conjugate_gradients(Ω, V₀, f!, gradf!, retract!, Proj!; ε=ε, max_iter=max_iter)
    tSt_cg = @elapsed VSt_cg, St_values_cg = conjugate_gradients(Ω, V₀, f!, gradf!, retract!, ProjSt!; ε=ε, max_iter=max_iter)
    tg_cg = @elapsed Vg_cg, g_values_cg = conjugate_gradients(Ω, V₀, g!, gradg!, retract!, ProjGr!; ε=ε, max_iter=max_iter)
    
    tp = @elapsed Vp, p_values = block_power_method(Ω, V₀; max_iter=max_iter*20, ε=ylow, fval = true)
    nf = length(f_values)
    ng = length(g_values)
    
    nf_cg = length(f_values_cg)
    ng_cg = length(g_values_cg)
    nSt_cg = length(St_values_cg)
    
    np = length(p_values)
    Pt = plot(legend = true, framestyle =:box, fontfamily = "Computer Modern", legendfontfamily = "Computer Modern", titlefontfamily = "Computer Modern", guidefontfamily = "Computer Modern", tickfontfamily = "Computer Modern", legendfontsize = 12, titlefontsize = 12, guidefontsize = 14, tickfontsize = 12, labelfontsize = 14)
    plot!(Vector(1:nf) .* (tf/nf), f_values, label="RGD on " * L"\mathrm{GrOSp}(n,2r)", yscale=:log10, linewidth=2, linestyle = :solid)
    plot!(Vector(1:ng) .* (tg/ng), g_values, label="RGD on " * L"\mathrm{Gr}(n,2r)", linewidth=2, linestyle = :dash)
    
    plot!(Vector(1:nf_cg) .* (tf_cg/nf_cg), f_values_cg, label="NCG on " * L"\mathrm{GrOSp}(n,2r)", linewidth=2, linestyle = :solid)
    plot!(Vector(1:nSt_cg) .* (tSt_cg/nSt_cg), St_values_cg, label="NCG on " * L"\mathrm{St}(n,2r)", linewidth=2, linestyle = :dash)
    plot!(Vector(1:ng_cg) .* (tg_cg/ng_cg), g_values_cg, label="NCG on " * L"\mathrm{Gr}(n,2r)", linewidth=2, linestyle = :dashdot)
    
    plot!(Vector(1:np) .* (tp/np), p_values, label="BPM", linewidth=2, linestyle = :dashdotdot)
    xlabel!("Time [s]")
    #ylabel!(L"\Vert \Omega V - V \Omega_\parallel \Vert_\mathrm{F} / \Vert \Omega \ \Vert_\mathrm{F}")
    ylabel!("Relative function value")
    ylims!(ylow, yhigh)
    xlims!(0, min(3 * minimum([tf, tg, tf_cg, tSt_cg, tg_cg, tp]), maximum([tf, tg, tf_cg, tSt_cg, tg_cg, tp])))
    if k == 1
        title!(L"(n,2r) = (" * string(n) * "," * string(2r) * ")" * " with random initialization")
        savefig(Pt, "./figures/first_order_time_armijo_" * string(n) * "_" * string(2r) * "_random.svg")
    else
        title!(L"(n,2r) = (" * string(n) * "," * string(2r) * ")" * " with Lanczos initialization")
        savefig(Pt, "./figures/first_order_time_armijo_" * string(n) * "_" * string(2r) * "_lanczos.svg")
    end
end
