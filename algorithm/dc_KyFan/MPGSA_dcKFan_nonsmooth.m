function [X_MPGSA_dcKFan, F_MPGSA_dcKFan,sparsity,time_MPGSA_dcKFan,iter,flag_succ,num_linesearch,mean_ssn, F , iteration, Vf_stop, SSN_num, inner_flag, num_inexact] = MPGSA_dcKFan_nonsmooth(option)
%% problem
%  min   mu*(||X||_1 - ||X||_(K)) - ||A^(1/2)*X||_1^2/tr(X'*B*X)
%  s.t.  X^T X = I_p
%
%% Algorithm input and output
%  * input: 
%     * option : provide the algorithm's parameters, matrices, tol and so on.
%  * output
%     * X_MPGSA_dcKFan : final value of X.
%     * F_MPGSA_dcKFan : final value of objective funtion.
%     * sparsity : final value of matrix sparsity, we set the elements which less than 1e-5 to 0.
%     * time_MPGSA_dcKFan : the array of CPU cputime of algorithm. 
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
Ahalf = option.Ahalf;   B = option.B;  X = option.phi_init;
p = option.p;   n = option.n;  mu = option.mu;
BX = B*X;
AX = Ahalf(X);

maxiter = option.maxiter;
tol = option.tol;
inner_iter = option.inner_iter;
inner_flag = 0;
t_min = 1e-4; % minimum stepsize
%% sparse term selection
%h = @(X) sum(mu.*sum(abs(X))) - mu * norm(X,'fro');
%h = @(X) sum(mu.*sum(abs(X)));
% l_{2,1} norm
K = option.K;
%K = 0.01 * n;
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

%% record the initial function value F_0, times, iteration
normAX = sum(sum(abs(AX)));
f = normAX^2;
g = sum(sum(X.*BX));
F = [-f / g + h1(X) - h2(X)]; tstart = tic; time_MPGSA_dcKFan = [0];   iteration = [0];

%% some count parameter
num_linesearch = 0;
num_inexact = 0;

%% linesearch parameter and initial t
alpha =1;
t = option.t;

SSN_num = 0;

%% main problem
for iter = 1:maxiter
    % gradient of function except for sparse term
    subgrad_KyFan = zeros(n,p);
    [sortX,pos] = sort(abs(X(:)),'descend');

    subgrad_KyFan(pos(1:K)) = sign(X(pos(1:K)));

    f_diff = 2 * f * BX / g^2 - 2 * normAX * Ahalf(sign(AX)) / g - mu * subgrad_KyFan;

    %% subproblem
    if alpha < t_min || num_inexact > 10
        inner_tol = max(5e-16, min(1e-14,1e-5*tol*t^2)); % subproblem inexact;
    else
        inner_tol = max(1e-13, min(1e-11,1e-3*tol*t^2));
    end
    if iter == 1
        %[PY,num_inner(iter),Lam, opt_sub(iter),in_flag] = Semi_newton_matrix_l21(n,p,X,t,X-t*f_diff,mu*t,inner_tol,prox_fun,zeros(p),Dn,pDn);
        [PY,num_inner(iter),Lam, opt_sub(iter),in_flag] = Semi_newton_matrix(n,p,X,t,X-t*f_diff,mu*t,inner_tol,prox_fun,inner_iter,zeros(p),Dn,pDn);
    else
        %[PY,num_inner(iter),Lam, opt_sub(iter),in_flag] = Semi_newton_matrix_l21(n,p,X,t,X-t*f_diff,mu*t,inner_tol,prox_fun,Lam,Dn,pDn);
        [PY,num_inner(iter),Lam, opt_sub(iter),in_flag] = Semi_newton_matrix(n,p,X,t,X-t*f_diff,mu*t,inner_tol,prox_fun,inner_iter,Lam,Dn,pDn);
    end
    SSN_num = SSN_num + 1;

    if in_flag == 1   % subprolem not exact.
        inner_flag = 1 + inner_flag;
    end
    
    %% judgement on whether to stop the algorithm
    D = PY-X; %descent direction D
    normDsquared=norm(D,'fro')^2;
    if  normDsquared/t^2 < tol  
        break;
    end
%     if norm(D,'fro') < tol * t
%         break;
%     end
    
    %% retraction based on polor decomposition
    [U, SIGMA, S] = svd(PY'*PY);   SIGMA =diag(SIGMA);    Z = PY*(U*diag(sqrt(1./SIGMA))*S');

    % use for linesearch judgement
    alpha = 1;
    BZ = B*Z;
    AZ = Ahalf(Z);
    fZ = sum(sum(abs(AZ)))^2;
    gZ = sum(sum(Z.*BZ));
    F_trial = -(fZ/gZ)+h1(Z)-h2(Z);

    %% linesearch
    while (F_trial > F(end) - 0.5/t*alpha*normDsquared) && (abs(F_trial-F(end))/max(1,abs(F(end)))>1e-12)
        % linesearch stepsize
        alpha = 0.5*alpha;
        linesearch_flag = 1;
        num_linesearch = num_linesearch+1;
        if alpha<t_min
            num_inexact = num_inexact + 1;
            break;
        end
        PY = X+alpha*D;
        %% retraction based on polor decomposition
        [U, SIGMA, S] = svd(PY'*PY);   SIGMA =diag(SIGMA);    Z = PY*(U*diag(sqrt(1./SIGMA))*S');

        BZ = B*Z;
        AZ = Ahalf(Z);
        fZ = sum(sum(abs(AZ)))^2;
        gZ = sum(sum(Z.*BZ));
        F_trial = -(fZ/gZ)+h1(Z)-h2(Z);
    end

    %% update and record function value, times, iteration 
    X = Z; BX = BZ; AX = AZ;    
    normAX = sum(sum(abs(AX)));
    f = fZ;
    g = gZ;
    F(end+1) = -(f/g) + h1(X) - h2(X);  time_MPGSA_dcKFan(end+1) = toc(tstart); iteration(end+1) = iter;
    
    if iter == maxiter
        flag_maxiter =1;
    end

end

% output result setting
X((abs(X)<=1e-5))=0;
X_MPGSA_dcKFan=X;
mean_ssn = sum(num_inner)/(iter-1);
if iter == maxiter && sqrt(normDsquared)/t > 1e20
    flag_succ = 0;
    sparsity  = 0;
    F_MPGSA_dcKFan = 0;
    Vf_stop = 0;
    print_format = 'MPGSA_dcKFan: algorithm does not converge within max iteration\n';
    fprintf(1,print_format);
else
    flag_succ = 1;
    sparsity= sum(sum(X_MPGSA_dcKFan==0))/(n*p);
    F_MPGSA_dcKFan =  F(end);
    Vf_stop = sqrt(normDsquared);

    print_format = 'MPGSA_dcKFan:                 %1.3f         %1.6e           %1.4f         %3.6f              %d                  %d               %1.2e             %d               %d\n';
    fprintf(1,print_format, iter, F(end), time_MPGSA_dcKFan(end),sparsity,num_linesearch,SSN_num,Vf_stop,inner_flag,num_inexact);
end
