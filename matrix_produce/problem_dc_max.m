function problem = problem_dc_max(para,mu)
%% Algorithm input and output
%  * input: 
%     * para : parameter of problem.
%     * mu   : parameter of sparse term.
%  * output
%     * A  
%     * B  
%     * X0



%rng(1);
%rng(5);
va = 1;
while va == 1
    k = para.K;
    %n = 100;
    n=para.n;
    
    Z = randn(k);
    
    [~,idx] = sort(abs(Z),'descend'); 
    sortZ = Z(idx);
    
    X_stationary = zeros(n,1);
    X_stationary(1:k) = sortZ(1:k) + sign(sortZ(1:k));
    X_stationary(k+1:k+2) = X_stationary(k);
    X_stationary = X_stationary / norm(X_stationary,2);
    
    b = 10 * rand(n,1);
    b = sort(b,'descend');
    B = diag(b);
    
    sub_KyFan = zeros(n,1);
    sub_KyFan(1:k) = sign(X_stationary(1:k));
    W = mu * (sign(X_stationary) - sub_KyFan);
    
    t = X_stationary' * B * X_stationary;
    U = 2 * B * X_stationary;
    
    M = -(diag(2 * X_stationary)/t - (U*(X_stationary .^ 2)')/(t^2));
    
    H = [M X_stationary]' * [M X_stationary];
    H=(H+H')/2;
    f = [M X_stationary]' * W;
    A1 = -ones(n,1);
    A1(end+1) = 0;
    A = diag(A1);
    c = zeros(n+1,1);
    %H=(H+H')/2;
    
    [x,~,flag,~] = quadprog(H,f,A,c);
    
    %flag
    a = x(1:n);
    r = x(end);
    
    testeq = norm((W + M * a + r * X_stationary),'fro');
    if testeq < 1e-6
        va = 0;
    end
end


A = diag(a);

problem.A = A; 
problem.B = B ;  
problem.OptVal = -max(a./b);
X_noise = (X_stationary + 0.01 * (-1+2*rand));
X0 = X_noise / norm(X_noise,2);
problem.X0 = X0; 
%problem.X0 = X_stationary;
problem.mu = mu;
problem.Xstar = X_stationary;
problem.Xnoise = X_noise;

end

