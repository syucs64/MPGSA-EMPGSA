function [out,flag_succ] = algo_MPGSA_dcKFan_nonsmooth(option)
%% organize the output of algorithm MPGSA_dcKFan_nonsmooth

addpath('algorithm\dc_KyFan\')

[X,Fval,sparsity,time,...
    end_iter,flag_succ,num_linesearch,mean_ssn,F, iteration, Vf_stop, SSN_num, SSN_fail, line_fail] = MPGSA_dcKFan_nonsmooth(option);

if flag_succ == 1
    out.X = X;
    out.time = time(end);
    out.times = time;
    out.iter = end_iter;
    out.fval = F(end);
    out.fvals = F;
	out.spar = sparsity;
    out.iteration = iteration;
    out.num_linesearch = num_linesearch;
    out.Vf_stop = Vf_stop;
    out.SSN_num = SSN_num;
    out.SSN_fail = SSN_fail;
    out.line_fail = line_fail;
else
    out.X = NaN;
    out.time = NaN;
    out.times = NaN;
    out.iter = NaN;
    out.fval = NaN;
    out.fvals = NaN;
	out.spar = NaN;
    out.iteration = NaN;
    out.num_linesearch = NaN;
    out.Vf_stop = NaN;
    out.SSN_num = NaN;
    out.SSN_fail = NaN;
    out.line_fail = NaN;
end
