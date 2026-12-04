using LinearAlgebra

#Solve Sylvester equation A * X - X * B = C for X
"""
    linop(A, B, X)

Returns the linear operator `A * X - X * B`.
"""
@views function linop(A::AbstractMatrix, B::AbstractMatrix, X::AbstractMatrix)
    return A * X - X * B
end

"""
    sylvester_CG(A, B, C)
Solve the Sylvester equation `A * X - X * B = C` using the Conjugate Gradient method. Returns the solution `X` and the residuals at each iteration. `A` and `B` are assumed to be skew-symmetric matrices.
"""
@views function sylvester_CG(A::AbstractMatrix, B::AbstractMatrix, C::AbstractMatrix)
    n = size(A, 1)
    p = size(B, 1)
    X = zeros(n, p)
    R = copy(C)
    P = zeros(n, p)
    μ = 0
    rold = 0
    rnew = dot(R, R)
    j = 1
    residuals = []
    max_iter = 4000
    while sqrt(rnew) > 5e-15 * (norm(A) + norm(B)) && j < max_iter
        P .*= μ
        P .+= linop(A, B, R)
        ν =  - rnew / dot(P, P)
        X .+= ν .* P
        R .-= ν .* linop(A, B, P)
        rold = rnew
        rnew = dot(R, R)
        μ = rnew / rold
        push!(residuals, sqrt(rnew) / (norm(A) + norm(B)))
        j += 1
    end
    
    return X, residuals
end
#=
n = 10
n2 = n÷2
r = 1
V = Matrix(qr(randn(n, 2r)).Q)
Q = Matrix(qr(randn(n, n)).Q)
J = [zeros(r,r) -I(r); I(r) zeros(r,r)]
Jn = [zeros(n2,n2) -I(n2); I(n2) zeros(n2,n2)]
Ω = randn(n, n)
Ω = (Ω - Ω')/2
Ωperp = (I - V * V') * Ω * (I - V * V')
Ωpar = V' * Ω * V
B = J#randn(2r, 2r)
B = B - B'
C = randn(n, 2r)
G = - (Ω * V - V * Ωpar)
X, residuals = sylvester_CG(Ω, B, C)
#X, residuals = sylvester_CG(Ωperp, Ωpar, G)
P = plot(residuals, title="Residuals of the CG method", xlabel="Iteration", ylabel="Residual", yscale=:log10)
display(P)
#display(Ωperp * X - X * Ωpar - G)
=#

@views function beta_skew_cg(A::AbstractMatrix, b::AbstractVector)
    n = size(A, 1)
    n2 = n ÷ 2
    Q = zeros(n, n)
    β = zeros(n-1)
    norm_b = norm(b)
    Q[:, 1] .= b ./ norm_b
    
    mul!(Q[:, 2], A, Q[:, 1], 1 , 0)
    β[1] = norm(Q[:, 2])
    Q[:, 2] ./= β[1]
    e1 = zeros(n)
    e1[1] = norm_b
    residuals = []
    Ak = Q[:, 1:2]' * A * Q[:, 1:2]
    yk = Ak \ e1[1:2]
    xk = Q[:, 1:2] * yk
    rk = norm(A'b - A'A * xk) / norm(A)
    push!(residuals, rk)
    for j in 2:2:n-2
        for k ∈ 1:2
            Q[:, j + k] .= A * Q[:, j + k - 1] + β[j + k - 2] * Q[:, j + k - 2]
            β[j + k - 1] = norm(Q[:, j + k])
            Q[:, j + k] ./= β[j + k - 1]
        end
        Ak = Q[:, 1:j+2]' * A * Q[:, 1:j+2]
        yk = Ak \ e1[1:j+2]
        xk = Q[:, 1:j+2] * yk
        rk = norm(A'b - A'A * xk) / norm(A)
        push!(residuals, rk)
    end
    
    return residuals
end

function greif_skew_cg(A::AbstractMatrix, b::AbstractVector)
    n = size(A, 1)
    X = zeros(n)
    R = copy(b)
    P = zeros(n)
    μ = 0
    rold = 0
    rnew = dot(R, R)
    j = 1
    residuals = []
    max_iter = 4000
    while sqrt(rnew) > 5e-15 * (norm(A) ) && j < max_iter
        P .*= μ
        P .+= A * R
        ν =  - rnew / dot(P, P)
        X .+= ν .* P
        R .-= ν .* A * P
        rold = rnew
        rnew = dot(R, R)
        μ = rnew / rold
        push!(residuals, norm(A'b - A'A * X) / (norm(A)))
        j += 1
    end
    
    return X, residuals
end


n = 20
A = randn(n, n)
A = A - A'
b = randn(n)
residuals = beta_skew_cg(A, b)
y, residuals2 = greif_skew_cg(A, b)
P = plot(residuals, title="Residuals of the CG method", xlabel="Iteration", ylabel="Residual", label="Beta's method")
plot!(residuals2, title="Residuals of the CG method", xlabel="Iteration", ylabel="Residual", label="Greif's method")
plot!(residuals, title="Residuals of the CG method", xlabel="Iteration", ylabel="Residual", label="Beta's method")
display(P)