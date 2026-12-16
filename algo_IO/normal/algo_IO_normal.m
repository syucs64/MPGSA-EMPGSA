function [out,flag_succ] = algo_IO_normal(option,algo_name)
%% I/O function —— control the input option, output result and select the algorithm
%  * input
%       * option     : algorithm's option 
%       * algo_name  : algorithm's name
%  * output
%       * out        : output result
%       * flag_succ  : count of the successful convergence situation

addpath('algorithm\normal\')
switch algo_name
    case {'MPGSA'}
        [output] = MPGSA(option);
%     case {'MPGSA_ada'}
%         [output] = MPGSA_ada(option);
%     case {'MPGSA_FISTA'}
%         [output] = MPGSA_FISTA(option);
    case {'almssn'}
        almssn_solver = SPCANewtonNew();
        almssn_solver = almssn_solver.init(option);
        almssn_solver = almssn_solver.run(option.tol);
        output = almssn_solver.record;
%     case {'SOC'}
%         [output] = SOC(option);
%     case {'PAMAL'}
%         [output] = PAMAL(option);
    case {'MPGSA_SPCA'}
        [output] = MPGSA_SPCA(option);
    case {'MPGSA_OCCA'}
        [output] = MPGSA_OCCA(option);
    
end

switch algo_name
    case {'MPGSA'}
        if output.flag_succ == 1
            out.X = output.X;
            out.time = output.time(end);
            out.times = output.time;
            out.iter = output.iteration(end);
            out.fval = output.F(end);
            out.fvals = output.F;
            out.spar = output.sparsity;
            out.iteration = output.iteration;
            out.num_linesearch = output.num_linesearch;
            out.Vf_stop = output.Vf_stop;
            out.SSN_num = output.SSN_num;
            out.SSN_fail = output.SSN_fail;
            out.line_fail = output.line_fail;
            out.SSN_SingleTime = sum(output.SSN_SingleTime) / output.SSN_num;
            flag_succ = 1;
        else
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
            out.SSN_SingleTime = NaN;
            flag_succ = 0;
        end
    case {'almssn'}
        out.X = almssn_solver.X;
        out.time = output.time(end);
        out.times = output.time;
        out.fval = output.loss(end);
        out.Fvals = output.loss;
	    out.spar = output.sparse(end);
        out.iteration = output.iteration;
        out.SSN_num = output.SSN_number;
        out.num_linesearch = output.num_linesearch;
        out.SSN_SingleTime = sum(output.SSN_SingleTime) / output.SSN_number;
        flag_succ = 1;

    case {'MPGSA_SPCA'}
        if output.flag_succ == 1
            out.X = output.X;
            out.time = output.time(end);
            out.times = output.time;
            out.iter = output.iteration(end);
            out.fval = output.F(end);
            out.fvals = output.F;
            out.spar = output.sparsity;
            out.iteration = output.iteration;
            out.num_linesearch = output.num_linesearch;
            out.Vf_stop = output.Vf_stop;
            out.SSN_num = output.SSN_num;
            out.SSN_fail = output.SSN_fail;
            out.line_fail = output.line_fail;
            out.SSN_SingleTime = sum(output.SSN_SingleTime) / output.SSN_num;
            flag_succ = 1;
        else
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
            out.SSN_SingleTime = NaN;
            flag_succ = 0;
        end
     case {'MPGSA_OCCA'}
        if output.flag_succ == 1
            out.X = output.X;
            out.Y = output.Y;
            out.time = output.time(end);
            out.times = output.time;
            out.iter = output.iteration(end);
            out.fval = output.F(end);
            out.fvals = output.F;
            out.spar_X = output.sparsity_X;
            out.spar_Y = output.sparsity_Y;
            out.iteration = output.iteration;
            out.num_linesearch = output.num_linesearch;
            out.Vf_stop = output.Vf_stop;
            out.SSN_num = output.SSN_num;
            out.SSN_fail = output.SSN_fail;
            out.line_fail = output.line_fail;
            out.SSN_SingleTime = sum(output.SSN_SingleTime) / output.SSN_num;
            flag_succ = 1;
        else
            out.time = NaN;
            out.times = NaN;
            out.iter = NaN;
            out.fval = NaN;
            out.fvals = NaN;
            out.spar_X = NaN;
            out.iteration = NaN;
            out.num_linesearch = NaN;
            out.Vf_stop = NaN;
            out.SSN_num = NaN;
            out.SSN_fail = NaN;
            out.line_fail = NaN;
            out.SSN_SingleTime = NaN;
            flag_succ = 0;
        end
end

end

