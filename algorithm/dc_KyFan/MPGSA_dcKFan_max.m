function [X_MPGSA_dcKFan_max, F_MPGSA_dcKFan_max,sparsity,time_MPGSA_dcKFan_max,iter,flag_succ,num_linesearch,mean_ssn, F , iteration, Vf_stop, SSN_num, inner_flag, num_inexact] = MPGSA_dcKFan_max(option)
%% problem
%  min   -tr(X^T A X)/tr(X^T B X) + mu * ||X||_1 - mu * ||X||_{(K)}
%  s.t.  X^T X = I_p
%
%% Algorithm input and output
%  * input:
%     * option : provide the algorithm's parameters, matrices, tol and so on.
%  * output
%     * X_MPGSA_dcKFan_max : final value of X.
%     * F_MPGSA_dcKFan_max : final value of objective funtion.
%     * sparsity : final value of matrix sparsity, we set the elements which less than 1e-5 to 0.
%     * time_MPGSA_dcKFan_max : the array of CPU cputime of algorithm.
%     * iter : final iter.
%     * flag_succ : judge for whether algorithm reach the convergence.
%     * num_linesearch : count for the linesearch.
%     * mean_ssn : count for the inner Semi-smooth-newton method.
%     * iteration : the array of iteration of algorithm.

%% safety check
if isfield(option,'phi_init')
    [nX,pX] = size(option.phi_init);
    if (option.n ~= nX) || (option.p ~= pX)
        error('Mismatching dimension');
    else
        if nX <= pX
            error('Dimension parameter n should not be smaller than p');
        end
    end
else
    error('Lack of initial matrix X');
end


%% initial points, parameter, dimension and matrices
A = option.A;   B = option.B;  X = option.phi_init;
p = option.p;   n = option.n;  mu = option.mu;
BX = B*X;
AX = A*X;

maxiter = option.maxiter;
tol = option.tol;
type = option.type;
inner_iter = option.inner_iter;
inner_flag = 0;
t_min = 1e-4; % minimum stepsize
t_max = 5;
%% sparse term selection

% l_{2,1} norm
%K= 0.01 * n;
K = option.K;
% h1 = @(X) mu*sum(sqrt(sum(X.^2, 2)));
% h2 = @(X) mu*kpNorm(vecnorm(X,2,2),K,1);
h1 = @(X) sum(mu.*sum(abs(X)));
h2 = @(X) mu*kpNorm(abs(X(:)),K,1);

%% method and parameter need for semi-smooth-newton method
prox_fun = @(b,lambda,p) proximal_l1(b,lambda,p);
%prox_fun = @(b,lambda,p) proximal_l21(b,lambda,p);
Dn = sparse(DuplicationM(p));
pDn = (Dn'*Dn)\Dn';
num_inner = zeros(maxiter,1);
opt_sub = num_inner;

%% Lipschitz parameter
if type == 1
    L = 2*abs(eigs(full(B),1));
    %  L=2*abs(eigs(B,1));
else
    L = 2*(svds(full(B),1))^2;
end

%% record the initial function value F_0, times, iteration
traceXAX = sum(sum(X.*(AX)));
traceXBX = sum(sum(X.*(BX)));

F = [-traceXAX / traceXBX + h1(X) - h2(X)]; tstart = tic; time_MPGSA_dcKFan_max = [0];   iteration = [0];

%% some count parameter
num_linesearch = 0;
num_inexact = 0;

%% linesearch parameter and initial t

alpha = 1;
%eta = 1e-14;
%eta = 1e-7;
eta = option.eta;

SSN_num = 0;
X_old = zeros(n,p);
dX_old = zeros(n, p);
t = 1 / L;
%% main problem
for iter = 1:maxiter
    % gradient of function except for sparse term
    t = 2*traceXBX^2/(traceXAX*L);
    %%{
    dX = 2 * traceXAX * BX / traceXBX^2;
    %dX = (2 * traceXAX * BX - 2 * AX * traceXBX) / traceXBX^2;
    delta_X = X - X_old;
    delta_dX = dX - dX_old;
    a = sum(sum(delta_X.*delta_X));
    b = abs(sum(sum(delta_X.*delta_dX)));
    if iter == 1
        t = 2*traceXBX^2/(traceXAX*L);
    elseif b ~= 0
        t = max(t_min, min(t_max, a/b));
    else
        t = t_max;
    end
    dX_old = dX;
    %}
    [sortX,pos] = sort(abs(X(:)),'descend');
    % Aeta = [];
    Aeta = pos(1:K);
    for j = 1:n-K
        if (sortX(K)-sortX(K+j) >= eta) || (sortX(K + j) < 1e-18)
            break;
        else
            Aeta(end+1) = pos(K+j);
        end
    end
    if length(Aeta)>K
        Keta = Aeta(K:end);
        num_Keta = 1;
        for j = 1:K-1
            if (sortX(K-j)-sortX(K+1) < eta)
                Keta(end+1) = pos(K-j);
                num_Keta = num_Keta + 1;
            else
                break;
            end
        end
        if (num_Keta == K)
            comAeta = combnk(Aeta,K);
        else
            comAeta = combnk(Keta,num_Keta);
            comAeta = [repmat(Aeta(1:K-num_Keta)',size(comAeta,1),1),comAeta];
        end
    else
        comAeta = Aeta';
    end
    len_comAeta = size(comAeta,1);


    %% subproblem
    if alpha < t_min || num_inexact > 10
        inner_tol = max(5e-16, min(1e-14,1e-5*tol*t^2)); % subproblem inexact;
    else
        inner_tol = max(1e-13, min(1e-11,1e-3*tol*t^2));
    end

    %maxpsi = sum(abs(X(pos(1:K))));
    maxpsi =h2(X);
    psi_Aeta = [];
    i_Aeta= [];
    PY = [];
    num_Aeta = 0;
    smoothGrad = 2 * traceXAX * BX / traceXBX^2 - 2 * AX / traceXBX;
    for i = 1:len_comAeta
        tempt = mu * sum(abs(X(comAeta(i,:))));
        if tempt > maxpsi - eta
            num_Aeta = num_Aeta + 1;
            psi_Aeta(num_Aeta) = tempt;
            i_Aeta(num_Aeta,:) = comAeta(i,:);
            psi_subgrad = zeros(n,p);
            psi_subgrad(comAeta(i,:)) = sign(X(comAeta(i,:)));
            f_diff = smoothGrad - mu * psi_subgrad;
            if iter == 1
                [PY(:,:,num_Aeta),num_inner(iter),Lam, opt_sub(iter),in_flag] = Semi_newton_matrix(n,p,X,t,X-t*f_diff,mu*t,inner_tol,prox_fun,inner_iter,zeros(p),Dn,pDn);
            else
                [PY(:,:,num_Aeta),num_inner(iter),Lam, opt_sub(iter),in_flag] = Semi_newton_matrix(n,p,X,t,X-t*f_diff,mu*t,inner_tol,prox_fun,inner_iter,Lam,Dn,pDn);
            end
            SSN_num = SSN_num + 1;
            if in_flag == 1   % subprolem not exact.
                inner_flag = 1 + inner_flag;
            end
        else
            continue;
        end
    end



    len_i_Aeta = size(i_Aeta,1);
    alpha = 1;
    F_trial_vector = zeros(len_i_Aeta, 1);
    F_V_vector = zeros(len_i_Aeta, 1);
    F_line = zeros(len_i_Aeta, 1);
    Z = zeros(n, p, len_i_Aeta);
    %% retraction based on polor decomposition
    for i = 1:len_i_Aeta
        [U, SIGMA, S] = svd(PY(:,:,i)'*PY(:,:,i));   SIGMA =diag(SIGMA);    Z(:,:,i) = PY(:,:,i)*(U*diag(sqrt(1./SIGMA))*S');
        BZ = B*Z(:,:,i);
        AZ = A*Z(:,:,i);
        traceZAZ = sum(sum(Z(:,:,i).* AZ));
        traceZBZ = sum(sum(Z(:,:,i).* BZ));
        F_trial_vector(i) = -(traceZAZ/traceZBZ) + h1(Z(:,:,i)) - h2(Z(:,:,i));
        F_V_vector(i) = F_trial_vector(i) + (alpha/(4*t))*norm(PY(:,:,i)-X,'fro')^2;
        F_line(i) = -(traceXAX/traceXBX) + h1(X) - psi_Aeta(i) - (alpha/(4*t))*norm(PY(:,:,i)-X,'fro')^2;
    end
    

    [~,i_hat] = min(F_V_vector);
    F_trial = F_trial_vector(i_hat);
    D_i_hat = PY(:,:,i_hat)-X;
    normDsquared=norm(D_i_hat,'fro')^2;
    activeNormSquared = empgsa_active_residual(X,K,sortX,i_Aeta,PY);
    if ~isempty(activeNormSquared) && activeNormSquared/t^2 < tol
        normDsquared = activeNormSquared;
        time_MPGSA_dcKFan_max(end) = toc(tstart);
        break;
    end
    %% linesearch
    while (F_trial > min(F_line) - (1/(4*t*alpha))*normDsquared) && ((F_trial-F(end))/(F(end))>1e-12)
        % linesearch stepsize
        alpha = 0.5*alpha;
        
        linesearch_flag = 1;
        num_linesearch = num_linesearch+1;
        if alpha<t_min
            num_inexact = num_inexact + 1;
            break;
        end
        %% retraction based on polor decomposition
        for i = 1:len_i_Aeta
            PY(:,:,i) = X + 0.5 * (PY(:,:,i) - X);
            [U, SIGMA, S] = svd(PY(:,:,i)'*PY(:,:,i));   SIGMA =diag(SIGMA);    Z(:,:,i) = PY(:,:,i)*(U*diag(sqrt(1./SIGMA))*S');
            BZ = B*Z(:,:,i);
            AZ = A*Z(:,:,i);
            traceZAZ = sum(sum(Z(:,:,i).* AZ));
            traceZBZ = sum(sum(Z(:,:,i).* BZ));
            F_trial_vector(i) = -(traceZAZ/traceZBZ) + h1(Z(:,:,i)) - h2(Z(:,:,i));
            F_V_vector(i) = F_trial_vector(i) + (1/(4*t*alpha))*norm(PY(:,:,i)-X,'fro')^2;
            F_line(i) = -(traceXAX/traceXBX) + h1(X) - psi_Aeta(i) - (1/(4*t*alpha))*norm(PY(:,:,i)-X,'fro')^2;
        end

        [~,i_hat] = min(F_V_vector);
        F_trial = F_trial_vector(i_hat);
        D_i_hat = PY(:,:,i_hat)-X;
        normDsquared=norm(D_i_hat,'fro')^2;
    end

    %% update and record function value, times, iteration
    X_old = X;
    X = Z(:,:,i_hat);
    AX = A * X;
    BX = B * X;
    traceXAX = sum(sum(X.*(AX)));
    traceXBX = sum(sum(X.*(BX)));

    F(end+1) = F_trial;  time_MPGSA_dcKFan_max(end+1) = toc(tstart); iteration(end+1) = iter;


    if iter == maxiter
        flag_maxiter =1;
    end
    

end

% output result setting
X((abs(X)<=1e-5))=0;
X_MPGSA_dcKFan_max=X;
mean_ssn = sum(num_inner)/(iter-1);
if iter == maxiter && sqrt(normDsquared)/t > 1e30
    flag_succ = 0;
    sparsity  = 0;
    F_MPGSA_dcKFan_max = 0;
    Vf_stop = 0;
    print_format = 'MPGSA_dcKFan_max: algorithm does not converge within max iteration\n';
    fprintf(1,print_format);
else
    flag_succ = 1;
    sparsity= sum(sum(X_MPGSA_dcKFan_max==0))/(n*p);
    F_MPGSA_dcKFan_max =  F(end);
    Vf_stop = sqrt(normDsquared);

    print_format = 'MPGSA_dcKFan_max:             %1.3f         %1.6e           %1.4f         %3.6f              %d                  %1.2e          %d                 %d               %d\n';
    fprintf(1,print_format, iter, F(end), time_MPGSA_dcKFan_max(end),sparsity,num_linesearch,Vf_stop,SSN_num,inner_flag,num_inexact);
end




