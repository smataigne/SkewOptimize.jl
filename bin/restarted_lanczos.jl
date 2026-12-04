@views function lanczos_iteration!(Ω, V, r, istart, α, β)
    #Lanczos iteration
    for i ∈ istart:r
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
end

@views function restarted_lanczos(Ω::AbstractMatrix, r::Int)
    n = size(Ω, 1)
    nω = norm(Ω)
    m = r
    p =  2(r + m)
    V = zeros(n, p)
    temp = zeros(n, 2r)
    qnext = zeros(n)
    α = zeros(2r)
    β = zeros(2r)
    v = randn(n)
    v ./= norm(v)
    V[:, 1] .= v
    mul!(V[:, 2r + 1], Ω, v, 1, 0.0)
    α[1] = norm(V[:, 2r + 1])
    V[:, 2r + 1] ./= α[1]
    istart = 2
    Σ = zeros(2r)
    lanczos_iteration!(Ω, V, 2r, istart, α, β)
    for iter ∈ 1:100
        #compyute the next Lanczos vector
        
        #Compute the SVD of the bidiagonal matrix and update V accordingly
        #display(Bidiagonal(α, copy(-β[2:end]), :U))
        SVD = svd(Bidiagonal(α, copy(-β[2:end]), :U))
        Σ .= SVD.S
        temp .= V[:, 1:2r]
        mul!(V[:, 1:2r], temp, SVD.V, 1.0, 0.0)
        temp .= V[:, 2r + 1:end]
        mul!(V[:, 2r + 1:end], temp, SVD.U, 1.0, 0.0)

        #Reorthogonalize the first Lanczos vectors
        for i ∈ 1:r
            for j ∈ 1:i-1
                V[:, i] .-= dot(V[:, j], V[:, i]) * V[:, j]
                V[:, i] .-= dot(V[:, 2r + j], V[:, i]) * V[:, 2r + j]
            end
            V[:, i] ./= norm(V[:, i])
            for j ∈ 1:i
                V[:, 2r + i] .-= dot(V[:, j], V[:, 2r + i]) * V[:, j]
                if j < i
                    V[:, 2r + i] .-= dot(V[:, 2r + j], V[:, 2r + i]) * V[:, 2r + j]
                end
            end
            V[:, 2r + i] ./= norm(V[:, 2r + i])
        end
        #Compute next Lanczos vector
        mul!(qnext, Ω, V[:, 3r], 1, 0)
        for j ∈ 1:r
            qnext .-= dot(V[:, j], qnext) * V[:, j]
            qnext .-= dot(V[:, 2r + j], qnext) * V[:, 2r + j]
        end
        βnext = norm(qnext)
        qnext ./= βnext
        if βnext < 1e-14 * nω
            println("Converged at iteration $iter !")
            return  [V[:, 1:r] V[:, (2r+1):3r]], Σ[1:r]
        else
            
            V[:, r + 1] .= qnext
            α[1:r] .= Σ[1:r]
            β[1:r] .= 0.0
            lanczos_iteration!(Ω, V, 2r, r+1, α, β)
        end
    end
    return [V[:, 1:r] V[:, (2r+1):3r]], Σ[1:r]
end