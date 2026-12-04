using LinearAlgebra, Plots, SkewLinearAlgebra, LaTeXStrings, BenchmarkTools

#= Simulation of Burgers equation

uₜ + (u * u)ₓ = 0 with u ≥ 0, x ∈ [-L, L],

which is equivalent to

uₜ + u * uₓ + uₓ * u = 0
=#

n = 100
n2 = n ÷ 2
L = 5
f(x::Number) = -10 * exp(-x^2) * sin(x/5)

dx = 2L / n
A = zeros(n , n)
E = zeros(n, n)
x = LinRange(-L, L - dx, n)
u = zeros(n)
@. u = f.(x)
ut = zeros(n)
temp = zeros(n)

for i in 1:n
    #Sixth order FD
    d = 60dx
    A[i, mod1(i + 1, n)]  = 45 / d
    A[i, mod1(i + 2, n)]  =  -9 / d
    A[i, mod1(i + 3, n)]  = 1 / d
    A[i, mod1(i - 1, n)] = -45 / d
    A[i, mod1(i - 2, n)] = 9 / d
    A[i, mod1(i - 3, n)] = -1 / d
end

#Discretize 
dt = 0.005
T = 2.0
nt = Int(T / dt)
P = plot(framestyle=:box, fontfamily = "Computer Modern", tickfontsize = 12)
anim = @animate for t ∈ 1:nt
    global u, A, ut, E
    E .= -(dt/2) .* (A * Diagonal(u) + Diagonal(u) * A)
    ut .= u
    mul!(ut, E, u, 1.0, 1.0)
    temp  = maximum(E, dims=2)
    E .= -dt .* (A * Diagonal(ut) + Diagonal(ut) * A)
    K = schur(E)
    V = K.vectors[:, 1:10]
    #E .= exp(V * K.Schur[1:10, 1:10] * V')
    E .= V * K.Schur[1:10, 1:10] * V'
    #plot(P, 1:n, svdvals(E), yscale=:log10)
    #display(norm(O - O'))
    #skewhermitian!(E)
    mul!(ut, E, u, 1.0, 1.0)
    #mul!(ut, E, u, 1.0, 0.0)
    u .= ut
    plot(P, x, u)
    ylims!(-1, 2)
end
gif(anim, "./figures/burgers.gif", fps = 24)