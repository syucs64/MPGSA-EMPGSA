function X = GEP(A, B, p)
    [n, ~] = size(A);
    X = orth(randn(n, p));
    a = sum(sum(X .* (A * X)));
    b = sum(sum(X .* (B * X)));
    mu = a / b;
    for iter = 1:100
        M = A - mu * B;
        [X, ~] = eigs(M, p, "largestreal");
        a = sum(sum(X .* (A * X)));
        b = sum(sum(X .* (B * X)));
        if abs(mu - a/b) <= 1e-5
            break;
        else
            mu = a/b;
        end
    end