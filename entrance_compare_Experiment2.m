clc; clear; close all;

% add the path 
addpath ./misc
addpath ./SSN_subproblem
addpath ./matrix_produce
addpath ./algo_IO/dc_KyFan/
addpath ./algorithm
warning('off')

% dimension for the matrix
n_set = [100;200;300;400;500;600;700;800;900;1000;1200;1500;2000;3000;4000;5000]; 
p_set = [1;2;3;4;5;6;7;8;9;10];

% sparse parameter
%mu_set = [0.005,0.007,0.07,0.5,2];
mu_set = [0.4,0.5,0.6,0.7,0.8,0.9,1,1.2,1.5,2];

% experiment parameter
% average number
%N = 20;
%N=10;
dcKfan=0;
dcKfan_max=0;
test_mu = 1.2;
K = 3;
eta = 1e-8;
for id_n = 1:1
    % select n for this test
    n = n_set(id_n);
    
    for id_p = 1:1 
        % select p for this test
        p = p_set(id_p);

        % success counting
        succ_no.MPGSA_dcKFan = 0;
        succ_no.MPGSA_dcKFan_ada = 0;
        succ_no.MPGSA_dcKFan_Tsearch = 0;
        succ_no.MPGSA_dcKFan_max = 0;
        succ_no.MPGSA_dcKFan_max_ada = 0;
        succ_no.MPGSA_dcKFan_max_Tsearch = 0;

        % algorithm run N times and then get the average as result
        for test_id = 1:50
            %rng(test_id);
            rng(test_id*10);
            % print parameter   
            fid=1;
            fprintf(fid,'-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------\n');
            fprintf(fid,'- n -- p -- mu --------\n');
            fprintf(fid,'%4d %3d    %3.3f \n',n,p,test_mu);
            fprintf(fid,'-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------\n');
            fprintf(fid,' Alg      *****************     Iter ************  Fval ********** Cputime ****** Sparsity *********** LineSearch ********** ||V||_F ******* SSN_num *** SSN_inexact_num *** lines_inexact_num\n');

            %% produce the problem's matrix
            problem_type = 2; % 0 = random ;  1 = problem matrix;  2 = problem dc max; other = problem PCA(B = I)
           
            %rng(test_id + 1);

%             if problem_type == 0
%                 para.n = n; para.p = p;
%                 produce_problem = problem_random(para,test_mu);
%             elseif problem_type == 1
%                 para.m = m; para.n = n; para.p = p;
%                 produce_problem = problem_Matrix(para,test_mu);
%             elseif problem_type == 2
                para.n = n; para.p = p;
                para.K = K;
                produce_problem = problem_dc_max(para,test_mu);
%             else 
%                 para.m = m; para.n = n; para.p = p;
%                 produce_problem = problem_PCA(para,test_mu);
%             end
            % MPGSA_dcKFan
        
            MPGSA_dcKFan_option = set_option(produce_problem,'MPGSA_dcKFan');
            MPGSA_dcKFan_option.K = K;
            [MPGSA_dcKFan_output,flag_succ.MPGSA_dcKFan] = algo_MPGSA_dcKFan(MPGSA_dcKFan_option);
            MPGSA_dcKFan.F(test_id) = MPGSA_dcKFan_output.fval;   MPGSA_dcKFan.iter(test_id) = MPGSA_dcKFan_output.iter;
            MPGSA_dcKFan.times(test_id) = MPGSA_dcKFan_output.time;   MPGSA_dcKFan.sparse(test_id) = MPGSA_dcKFan_output.spar;    
            MPGSA_dcKFan.num_linesearch(test_id) = MPGSA_dcKFan_output.num_linesearch;
            MPGSA_dcKFan.Vf_stop(test_id) = MPGSA_dcKFan_output.Vf_stop;
            MPGSA_dcKFan.SSN_num(test_id) = MPGSA_dcKFan_output.SSN_num;
            MPGSA_dcKFan.SSN_fail(test_id) = MPGSA_dcKFan_output.SSN_fail;
            MPGSA_dcKFan.line_fail(test_id) = MPGSA_dcKFan_output.line_fail;
            if flag_succ.MPGSA_dcKFan == 1
                succ_no.MPGSA_dcKFan = succ_no.MPGSA_dcKFan + 1;
            end


            % MPGSA_dcKFan_max
            MPGSA_dcKFan_max_option = set_option(produce_problem,'MPGSA_dcKFan_max');
            MPGSA_dcKFan_max_option.K = K;
            MPGSA_dcKFan_max_option.eta = eta;
            [MPGSA_dcKFan_max_output,flag_succ.MPGSA_dcKFan_max] = algo_MPGSA_dcKFan_max(MPGSA_dcKFan_max_option);
            MPGSA_dcKFan_max.F(test_id) = MPGSA_dcKFan_max_output.fval;   MPGSA_dcKFan_max.iter(test_id) = MPGSA_dcKFan_max_output.iter;
            MPGSA_dcKFan_max.times(test_id) = MPGSA_dcKFan_max_output.time;   MPGSA_dcKFan_max.sparse(test_id) = MPGSA_dcKFan_max_output.spar;    
            MPGSA_dcKFan_max.num_linesearch(test_id) = MPGSA_dcKFan_max_output.num_linesearch;
            MPGSA_dcKFan_max.Vf_stop(test_id) = MPGSA_dcKFan_max_output.Vf_stop;
            MPGSA_dcKFan_max.SSN_num(test_id) = MPGSA_dcKFan_max_output.SSN_num;
            MPGSA_dcKFan_max.SSN_fail(test_id) = MPGSA_dcKFan_max_output.SSN_fail;
            MPGSA_dcKFan_max.line_fail(test_id) = MPGSA_dcKFan_max_output.line_fail;
            if flag_succ.MPGSA_dcKFan_max == 1
                succ_no.MPGSA_dcKFan_max = succ_no.MPGSA_dcKFan_max + 1;
            end


            dcKfan=dcKfan+(abs(produce_problem.OptVal-MPGSA_dcKFan_output.fval)<=1e-6);
            dcKfan_max=dcKfan_max+(abs(produce_problem.OptVal-MPGSA_dcKFan_max_output.fval)<=1e-6);
        end
    end

    %% record the average result
    % iter
    iter.MPGSA_dcKFan(id_n) =  sum(MPGSA_dcKFan.iter(~isnan(MPGSA_dcKFan.iter)))/succ_no.MPGSA_dcKFan;
    iter.MPGSA_dcKFan_max(id_n) =  sum(MPGSA_dcKFan_max.iter(~isnan(MPGSA_dcKFan_max.iter)))/succ_no.MPGSA_dcKFan_max;


    % Fval
    Fval.MPGSA_dcKFan(id_n) =  sum(MPGSA_dcKFan.F(~isnan(MPGSA_dcKFan.F)))/succ_no.MPGSA_dcKFan;
    Fval.MPGSA_dcKFan_max(id_n) =  sum(MPGSA_dcKFan_max.F(~isnan(MPGSA_dcKFan_max.F)))/succ_no.MPGSA_dcKFan_max;


    % time
    time.MPGSA_dcKFan(id_n) =  sum(MPGSA_dcKFan.times(~isnan(MPGSA_dcKFan.times)))/succ_no.MPGSA_dcKFan;
    time.MPGSA_dcKFan_max(id_n) =  sum(MPGSA_dcKFan_max.times(~isnan(MPGSA_dcKFan_max.times)))/succ_no.MPGSA_dcKFan_max;


    % sparsity
    sparsity.MPGSA_dcKFan(id_n) =  sum(MPGSA_dcKFan.sparse(~isnan(MPGSA_dcKFan.sparse)))/succ_no.MPGSA_dcKFan;
    sparsity.MPGSA_dcKFan_max(id_n) =  sum(MPGSA_dcKFan_max.sparse(~isnan(MPGSA_dcKFan_max.sparse)))/succ_no.MPGSA_dcKFan_max;


    % num_linesearch
    num_linesearch.MPGSA_dcKFan(id_n) =  sum(MPGSA_dcKFan.num_linesearch(~isnan(MPGSA_dcKFan.num_linesearch)))/succ_no.MPGSA_dcKFan;
    num_linesearch.MPGSA_dcKFan_max(id_n) =  sum(MPGSA_dcKFan_max.num_linesearch(~isnan(MPGSA_dcKFan_max.num_linesearch)))/succ_no.MPGSA_dcKFan_max;


    % Vf_stop
    Vf_stop.MPGSA_dcKFan(id_n) =  sum(MPGSA_dcKFan.Vf_stop(~isnan(MPGSA_dcKFan.Vf_stop)))/succ_no.MPGSA_dcKFan;
    Vf_stop.MPGSA_dcKFan_max(id_n) =  sum(MPGSA_dcKFan_max.Vf_stop(~isnan(MPGSA_dcKFan_max.Vf_stop)))/succ_no.MPGSA_dcKFan_max;


    % SSN_num
    SSN_num.MPGSA_dcKFan(id_n) =  sum(MPGSA_dcKFan.SSN_num(~isnan(MPGSA_dcKFan.SSN_num)))/succ_no.MPGSA_dcKFan;
    SSN_num.MPGSA_dcKFan_max(id_n) =  sum(MPGSA_dcKFan_max.SSN_num(~isnan(MPGSA_dcKFan_max.SSN_num)))/succ_no.MPGSA_dcKFan_max;

    % SSN_fail
    SSN_fail.MPGSA_dcKFan(id_n) =  sum(MPGSA_dcKFan.SSN_fail(~isnan(MPGSA_dcKFan.SSN_fail)))/succ_no.MPGSA_dcKFan;
    SSN_fail.MPGSA_dcKFan_max(id_n) =  sum(MPGSA_dcKFan_max.SSN_fail(~isnan(MPGSA_dcKFan_max.SSN_fail)))/succ_no.MPGSA_dcKFan_max;


    % line_fail
    line_fail.MPGSA_dcKFan(id_n) =  sum(MPGSA_dcKFan.line_fail(~isnan(MPGSA_dcKFan.line_fail)))/succ_no.MPGSA_dcKFan;
    line_fail.MPGSA_dcKFan_max(id_n) =  sum(MPGSA_dcKFan_max.line_fail(~isnan(MPGSA_dcKFan_max.line_fail)))/succ_no.MPGSA_dcKFan_max;


    %% print out the average result
    fprintf(fid,'===============================================================================================================================================================================================\n');
    fprintf(fid,'- n -- p -- mu --------\n');
    fprintf(fid,'%4d %3d    %3.3f \n',n,p,test_mu);
    fprintf(fid,'-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------\n');
    fprintf(fid,' Alg      *****************     Iter ************  Fval ********** Cputime ****** Sparsity *********** LineSearch ********** ||V||_F ******* SSN_num *** SSN_inexact_num *** lines_inexact_num\n');
    print_format = 'MPGSA_dcKFan:                %1.3f          %1.6e          %1.4f         %3.6f            %1.3f                  %1.2e        %1.3f                 %d               %d\n';
    fprintf(fid,print_format, iter.MPGSA_dcKFan(id_n), Fval.MPGSA_dcKFan(id_n), time.MPGSA_dcKFan(id_n),sparsity.MPGSA_dcKFan(id_n),num_linesearch.MPGSA_dcKFan(id_n),Vf_stop.MPGSA_dcKFan(id_n),SSN_num.MPGSA_dcKFan(id_n),SSN_fail.MPGSA_dcKFan(id_n),line_fail.MPGSA_dcKFan(id_n));
    print_format = 'MPGSA_dcKFan_max:            %1.3f          %1.6e          %1.4f         %3.6f            %1.3f                  %1.2e        %1.3f                 %d               %d\n';
    fprintf(fid,print_format, iter.MPGSA_dcKFan_max(id_n), Fval.MPGSA_dcKFan_max(id_n), time.MPGSA_dcKFan_max(id_n),sparsity.MPGSA_dcKFan_max(id_n),num_linesearch.MPGSA_dcKFan_max(id_n),Vf_stop.MPGSA_dcKFan_max(id_n),SSN_num.MPGSA_dcKFan_max(id_n),SSN_fail.MPGSA_dcKFan_max(id_n),line_fail.MPGSA_dcKFan_max(id_n));
    dcKfan
    dcKfan_max
end