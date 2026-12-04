using LinearAlgebra, Plots, LaTeXStrings
include("../src/Utils.jl")
include("../src/first_order_optimization.jl")
include("../src/conjugate_gradient_optimization.jl")


function qrretract!(V::AbstractMatrix) 
    QR = qr(V)
    return Matrix(QR.Q) * Diagonal(sign.(diag(QR.R)))
end

n = 100
r = 10
J = [zeros(r,r) -I(r); I(r) zeros(r,r)]
Ω = randn(n, n)
Ω = (Ω - Ω') / 2
V₀ = Matrix(qr(randn(n, 2r)).Q)
ε = 1e-6; max_iter = 200; ylow= ε; yhigh=1e0
#=
α = 0.5/ opnorm(Ω)
tf_qr = @elapsed Vf_qr, f_values_qr = rgd_optimize(Ω, V₀, f!, gradf!, qrretract!; max_iter=max_iter, ε=ε, α=α)
tf_polar = @elapsed Vf_polar, f_values_polar = rgd_optimize(Ω, V₀, f!, gradf!, retract!; max_iter=max_iter, ε=ε, α=α)
tf_cg_qr = @elapsed Vf_cg_qr, f_values_cg_qr = conjugate_gradients_cst_stepsize(Ω, V₀, f!, gradf!, qrretract!, Proj!; ε=ε, max_iter=max_iter, α=α)
tf_cg_polar = @elapsed Vf_cg_polar, f_values_cg_polar = conjugate_gradients_cst_stepsize(Ω, V₀, f!, gradf!, retract!, Proj!; ε=ε, max_iter=max_iter, α=α)
=#
tf_qr = @elapsed Vf_qr, f_values_qr = armijo_rgd_optimize(Ω, V₀, f!, gradf!, qrretract!; max_iter=max_iter, ε=ε)
tf_polar = @elapsed Vf_polar, f_values_polar = armijo_rgd_optimize(Ω, V₀, f!, gradf!, retract!; max_iter=max_iter, ε=ε)
tf_cg_qr = @elapsed Vf_cg_qr, f_values_cg_qr = conjugate_gradients(Ω, V₀, f!, gradf!, qrretract!, Proj!; ε=ε, max_iter=max_iter)
tf_cg_polar = @elapsed Vf_cg_polar, f_values_cg_polar = conjugate_gradients(Ω, V₀, f!, gradf!, retract!, Proj!; ε=ε, max_iter=max_iter)

nf_qr = length(f_values_qr)
nf_polar = length(f_values_polar)
nf_cg_qr = length(f_values_cg_qr)
nf_cg_polar = length(f_values_cg_polar)

P = plot(framestyle =:box, fontfamily = "Computer Modern", legendfontfamily = "Computer Modern", titlefontfamily = "Computer Modern", guidefontfamily = "Computer Modern", tickfontfamily = "Computer Modern", legendfontsize = 12, titlefontsize = 12, guidefontsize = 14, tickfontsize = 12, labelfontsize = 14, legend = :right)
plot!(1:nf_qr, f_values_qr, label="RGD with QR retraction on " * L"\overline{f}", yscale=:log10, linewidth=2, linestyle = :solid)
plot!(1:nf_cg_qr, f_values_cg_qr, label="NCG with QR retraction on " * L"\overline{f}", linewidth=2, linestyle = :dot)
plot!(1:nf_polar, f_values_polar, label="RGD with polar retraction on " * L"\overline{f}", linewidth=2, linestyle = :dash)
plot!(1:nf_cg_polar, f_values_cg_polar, label="NCG with polar retraction on " * L"\overline{f}", linewidth=2, linestyle = :dashdot)
xlabel!("Iteration")
ylabel!(L"\Vert \Omega V - V \Omega_\parallel \Vert_\mathrm{F} / \Vert \Omega \ \Vert_\mathrm{F}")
ylims!(ylow, yhigh)
title!("QR-based vs polar-based retraction")
savefig(P, "./figures/qr_vs_polar_retraction_" * string(n) * "_" * string(2r) * ".pdf")
display(P)