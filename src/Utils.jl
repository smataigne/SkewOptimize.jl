using LinearAlgebra, SkewLinearAlgebra

"""
    f!(Ωpar, temp_pp)

Evaluate the symplectic objective
`0.5 * tr(Ωpar * J)`, storing the intermediate product in `temp_pp`.
"""
@views function f!(Ωpar::AbstractMatrix, temp_pp::AbstractMatrix)
    global J
    mul!(temp_pp, Ωpar, J, 1.0, 0.0)
    return 0.5 * tr(temp_pp)
end

"""
    gradf!(ΩV, V, Ωpar, G, temp_pp)

Compute the Riemannian gradient of `f!` at `V` and store it in `G`.
The matrix `temp_pp` is used as workspace.
"""
@views function gradf!(ΩV::AbstractMatrix, V::AbstractMatrix, Ωpar::AbstractMatrix, G::AbstractMatrix, temp_pp::AbstractMatrix)
    global J
    mul!(G, ΩV, J, 1.0, 0.0)
    mul!(temp_pp, Ωpar, J, 1.0, 0.0)
    mul!(G, V, hermitianpart!(temp_pp), -1.0, 1.0)
    return G
end

"""
    Proj!(V, Z, temp_pp)

Project `Z` onto the tangent space of the quotient manifold represented by
`V`, using `temp_pp` as a workspace.
The projection is performed in place and `Z` is returned.
"""
@views function Proj!(V, Z::AbstractMatrix, temp_pp::AbstractMatrix)
    mul!(temp_pp, V', Z, 1.0, 0.0)
    K = temp_pp
    mul!(Z, V, K, -1.0, 1.0)
    K = skewhermitian!(K).data
    mul!(Z, V,K + J * K * J, 0.5, 1.0)
    return Z
end

"""
    Hessf!(Ω, Ωη, Ωpar, V, η, Θ, temp_np)

Compute the Riemannian Hessian of `f!` at `V` in the direction `η`.
The result is stored in `temp_np`; `Ωη` and `Θ` are workspaces.
"""
@views function Hessf!(Ω::AbstractMatrix, Ωη::AbstractMatrix, Ωpar::AbstractMatrix, V::AbstractMatrix, η::AbstractMatrix, Θ::AbstractMatrix, temp_np::AbstractMatrix)
    global J
    
    p = size(V, 2)
    mul!(Ωη, Ω, η, 1.0, 0.0)
    mul!(temp_np, Ωη, J, 1.0, 0.0)
    mul!(temp_np, η, hermitianpart!(Ωpar * J), -1.0, 1.0)
    Hη = Proj!(V,  temp_np, Θ)
    return Hη
end

"""
    ProjSt!(V, Z, temp_pp)

Project `Z` onto the tangent space of the Stiefel manifold at `V`.
The projection is performed in place, using `temp_pp` as workspace.
"""
@views function ProjSt!(V, Z::AbstractMatrix, temp_pp::AbstractMatrix)
    mul!(temp_pp, V', Z, 1.0, 0.0)
    mul!(Z, V, hermitianpart!(temp_pp), -1.0, 1.0)
    return Z
end
"""
    HessfSt!(Ω, Ωη, Ωpar, V, η, Θ, temp_np)

Compute the Stiefel-manifold Hessian of `f!` at `V` in the direction `η`.
The result is stored in `temp_np`; `Ωη` and `Θ` are workspaces.
"""
@views function HessfSt!(Ω::AbstractMatrix, Ωη::AbstractMatrix, Ωpar::AbstractMatrix, V::AbstractMatrix, η::AbstractMatrix, Θ::AbstractMatrix, temp_np::AbstractMatrix)
    global J
    
    p = size(V, 2)
    mul!(Ωη, Ω, η, 1.0, 0.0)
    mul!(temp_np, Ωη, J, 1.0, 0.0)
    mul!(temp_np, η, hermitianpart!(Ωpar * J), -1.0, 1.0)
    Hη = ProjSt!(V,  temp_np, Θ)
    return Hη
    #return Proj!(V,  Ω * η * J - η * hermitianpart!(Ωpar * J), temp_np[1:size(V, 2), 1:size(V, 2)])
end

"""
    g!(Ωpar, temp_pp)

Evaluate the negative half nuclear norm of `Ωpar`, using `temp_pp` as
workspace.
"""
@views function g!(Ωpar::AbstractMatrix, temp_pp::AbstractMatrix)
    temp_pp .= Ωpar
    return -0.5 * sum(svdvals!(temp_pp))
end

"""
    gradg!(ΩV, V, Ωpar, G, Θ)

Compute the Riemannian gradient of `g!` at `V` and store it in `G`.
The matrix `Θ` is used as workspace for the polar factor of `Ωpar`.
"""
@views function gradg!(ΩV::AbstractMatrix, V::AbstractMatrix, Ωpar::AbstractMatrix, G::AbstractMatrix, Θ::AbstractMatrix)
    mul!(ΩV, V, Ωpar, -1.0, 1.0)
    Θ .= Ωpar
    Θ .= retract!(Θ)
    return mul!(G, ΩV, Θ, 1.0, 0.0)
end

@views function ProjGr!(V, Z::AbstractMatrix, temp_pp::AbstractMatrix)
    mul!(temp_pp, V', Z, 1.0, 0.0)
    mul!(Z, V, temp_pp, -1.0, 1.0)
    return Z
end

"""
    Hessg!(Ω, Ωη, Ωpar, V, η, Θ, temp_np)

Compute the Hessian action of `g!` at `V` in the direction `η`.
The result is stored in `temp_np`, with `Ωη` and `Θ` used as workspaces.
"""
@views function Hessg!(Ω::AbstractMatrix, Ωη::AbstractMatrix, Ωpar::AbstractMatrix, V::AbstractMatrix, η::AbstractMatrix, Θ::AbstractMatrix, temp_np::AbstractMatrix)
    p = size(V, 2)
    mul!(Ωη, Ω, η, 1.0, 0.0)
    mul!(Ωη, η, Ωpar, -1.0, 1.0)
    mul!(temp_np[1:p, 1:p], V', Ωη, 1.0, 0.0)
    mul!(Ωη, V, temp_np[1:p, 1:p], -1.0, 1.0)
    mul!(temp_np, Ωη, Θ, 1.0, 0.0)
    return temp_np
end

@views function invariance!(ΩV::AbstractMatrix, V::AbstractMatrix, Ωpar::AbstractMatrix, G::AbstractMatrix)
    G .= ΩV 
    return mul!(G, V, Ωpar, -1.0, 1.0)
end



"""
    h!(Ωpar, temp_pp)

Evaluate `0.5 * tr(Ωpar^2)`, using `temp_pp` to store the matrix square.
"""
@views function h!(Ωpar::AbstractMatrix, temp_pp::AbstractMatrix)
    mul!(temp_pp, Ωpar, Ωpar, 1.0, 0.0)
    return 0.5 * tr(temp_pp)
end

"""
    gradh!(ΩV, V, Ωpar, G, temp_pp)

Compute the Riemannian gradient of `h!` at `V` and store it in `G`.
The matrix `ΩV` is updated as workspace.
"""
@views function gradh!(ΩV::AbstractMatrix, V::AbstractMatrix, Ωpar::AbstractMatrix, G::AbstractMatrix, temp_pp::AbstractMatrix)
    mul!(ΩV, V, Ωpar, -1.0, 1.0)
    mul!(G, ΩV, Ωpar, 1.0, 0.0)
    return G
end

@views function compute_matrices!(Ω::AbstractMatrix, ΩV::AbstractMatrix, V::AbstractMatrix, Ωpar::AbstractMatrix)
    mul!(ΩV, Ω, V, 1.0, 0.0)
    mul!(Ωpar, V', ΩV, 1.0, 0.0)
    return 
end

"""
    retract!(X)

Retract `X` onto the Stiefel manifold using the polar decomposition.
"""
@views function retract!(X::AbstractMatrix{T}) where T
    #=
    X ./= norm(X)
    n, p = size(X)
    e = Inf
    ε = eps(real(T)) * sqrt(p) * 10
    E = similar(X, p, p)
    Xnew = similar(X, n, p)
    iter = 100
    while e > ε && iter > 0
        iter -= 1
        mul!(E, X', X)
        Xnew .= X
        mul!(Xnew, X, E, -0.5, 1.5)
        X .= Xnew
        for j ∈ 1:p
            E[j, j] -= 1
        end
        e = norm(E)
    end
    =#
    X = X * inv(sqrt(Symmetric(X' * X)))

    return X
end

"""
    gramschmidt!(V)

Orthonormalize the columns of `V` in place using the modified
Gram-Schmidt procedure, and return `V`.
"""
@views function gramschmidt!(V::AbstractMatrix) 
    p = size(V, 2)
    for j ∈ 1:p
        for i in 1:j-1
            V[:, j] .-= (V[:, i]' * V[:, j]) * V[:, i]
        end
        V[:, j] ./= norm(V[:, j])
    end
    return V
end

@views function lanczos_starting_point(Ω::AbstractMatrix, r::Int)
    n = size(Ω, 1)
    p = 2r
    V = zeros(n, p)
    temp = zeros(n, r)
    α = zeros(r)
    β = zeros(r)
    v = randn(n)
    v ./= norm(v)
    V[:, 1] .= v
    mul!(V[:, r + 1], Ω, v, 1, 0.0)
    α[1] = norm(V[:, r + 1])
    V[:, r + 1] ./= α[1]
 
    for i ∈ 2:r
        mul!(V[:, i], Ω, V[:, r + i - 1], 1, 0)
        for j ∈ 1:i-1
            V[:, i] .-= dot(V[:, j], V[:, i]) * V[:, j]
            V[:, i] .-= dot(V[:, r + j], V[:, i]) * V[:, r + j]
        end
        β[i] = norm(V[:, i])
        V[:, i] ./= β[i]
        mul!(V[:, r + i], Ω, V[:, i], 1, 0)
        for j ∈ 1:i-1
            V[:, r + i] .-= dot(V[:, r + j], V[:, r + i]) * V[:, r + j]
            V[:, r + i] .-= dot(V[:, j], V[:, r + i]) * V[:, j]
        end
        α[i] = norm(V[:, r + i])
        V[:, r + i] ./= α[i]
    end
    #=
    SVD = svd(Bidiagonal(α, copy(-β[2:end]), :U))
    temp .= V[:, 1:r]
    mul!(V[:, 1:r], temp, SVD.V, 1.0, 0.0)
    temp .= V[:, r + 1:2r]
    mul!(V[:, r + 1:2r], temp, SVD.U, 1.0, 0.0)
    =#
    return V
end

@views function basic_lanczos(Ω::AbstractMatrix, r::Int)
    n = size(Ω, 1)
    V = zeros(n, 2r)
    α = zeros(r)
    β = zeros(r)
    v = randn(n)
    v ./= norm(v)
    V[:, 1] .= v
    mul!(V[:, r + 1], Ω, v, 1, 0.0)
    α[1] = norm(V[:, r + 1])
    V[:, r + 1] ./= α[1]
 
    for i ∈ 2:r
        V[:, i] .= V[:, i - 1]
        mul!(V[:, i], -Ω, V[:, r + i - 1], 1, -α[i - 1])
        β[i] = norm(V[:, i])
        V[:, i] ./= β[i]

        V[:, r + i] .= V[:, r + i - 1]
        mul!(V[:, r + i], Ω, V[:, i], 1, -β[i])
        α[i] = norm(V[:, r + i])
        V[:, r + i] ./= α[i]
    end
    return V
end

"""
    coef(l)

Compute the scalar coefficient used in the Cholesky-based Halley iteration
for the polar decomposition.
"""
function coef(l::Number)
    d = cbrt(4 * (1 - l * l)/ l^4)
    c = sqrt(1 + d)
    return c + 0.5 * sqrt(8 - 4 * d + 8 * (2 - l * l) / (l * l * c))
end

"""
    polarchol!(X::AbstractMatrix{T}) where T

Compute the polar factor of a skew-symmetric matrix `X` using the
Cholesky-based Halley method of Nakatsukasa, Bai, and Gygi,
"Optimizing Halley's iteration for computing the matrix polar decomposition",
SIAM J. Matrix Anal. Appl., 2010.

The input matrix is scaled and updated in place. The returned polar factor
is skew-symmetric when the dimension of `X` is even.

The method requires `X` to be well-conditioned.
""" 
@views function polarchol!(X::AbstractMatrix{T}) where T
    n = size(X, 1)
    ε =  10 * sqrt(n) * eps(T)
    α = norm(X)
    β = eps(T)
    try
        #β = 1 / (opnorm(inv(X), 1) * sqrt(n))
        F = LinearAlgebra.LAPACK.getrf!(copy(X))      # LU factors
        anorm = opnorm(X, 1)
        rcond = LinearAlgebra.LAPACK.gecon!('1', F[1], anorm)
        invnorm1 = 1/(rcond*anorm) 
        β = 1 / (invnorm1 * sqrt(n)) 
    catch
        β = eps(T)
    end
    X ./= α
    l = β / α
    temp = zeros(n, n)
    H = zeros(n, n)
    mul!(H, X', X, 1, 0)
    e = 1
    while e > ε
        a = coef(l)
        b = (a - 1)^2 / 4
        c = a + b - 1
        mul!(temp, X, Symmetric(H), 1, 0)
        X .*= a
        @. X += b * temp
        H .*= c
        H .+= I(n)
        X = X / Symmetric(H)
        skewhermitian!(X)
        l = l * (a + b *l *l)/(1 + c * l * l)
        mul!(H, X', X, 1, 0)
        e = norm(Symmetric(H) - I(n))
    end 
    return X
end