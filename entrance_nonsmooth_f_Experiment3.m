clc; clear; close all;
warning('off', 'all');
% add the path 
addpath ./misc
addpath ./SSN_subproblem
addpath ./matrix_produce
addpath ./algo_IO
addpath ./algorithm
addpath ./algo_IO/dc_KyFan/
addpath ./toolbox/manopt/manopt/tools/
addpath ./toolbox/manopt/manopt/manifolds/stiefel/
addpath ./libsvm-3.33/matlab/
addpath ./algorithm/dc_KyFan/

train_n1 = 250;
train_n2 = 250;
train_n3 = 250;
train_n4 = 250;
test_n1 = 500;
test_n2 = 500;
test_n3 = 500;
test_n4 = 500;
n = 500;
p = 3;
mu = 49.5;
K = 50;
t = 0.003;
eta = 1e-7;
N = 1;
N = 50;

accuracy_MPGSA_dcKFan = zeros(N, 1);
accuracy_MPGSA_dcKFan_max = zeros(N, 1);

for trial_id = 1:N
    disp(trial_id);
    %设置标签
    train_label = ones(train_n1 + train_n2 + train_n3 + train_n4, 1);
    train_label(train_n1 + 1 :  train_n1 + train_n2) = 2;
    train_label(train_n1 + train_n2 + 1 :  train_n1 + train_n2 + train_n3) = 3;
    train_label(train_n1 + train_n2 + train_n3 + 1 :  end) = 4;

    test_label = ones(test_n1 + test_n2 + test_n3 + test_n4, 1);
    test_label(test_n1 + 1 :  test_n1 + test_n2) = 2;
    test_label(test_n1 + test_n2 + 1 :  test_n1 + test_n2 + test_n3) = 3;
    test_label(test_n1 + test_n2 + test_n3 + 1 :  end) = 4;

    %生成4类数据
    para.n1 = train_n1 + test_n1;
    para.n2 = train_n2 + test_n2;
    para.n3 = train_n3 + test_n3;
    para.n4 = train_n4 + test_n4;

    para.n = n;
    para.id = trial_id;
    data_matrix = produce_fourclasses(para);
    train_class1 = data_matrix.class1(1: train_n1, :);
    train_class2 = data_matrix.class2(1: train_n2, :);
    train_class3 = data_matrix.class3(1: train_n3, :);
    train_class4 = data_matrix.class4(1: train_n4, :);

    test_class1 = data_matrix.class1(train_n1 + 1: end, :);
    test_class2 = data_matrix.class2(train_n2 + 1: end, :);
    test_class3 = data_matrix.class3(train_n3 + 1: end, :);
    test_class4 = data_matrix.class4(train_n4 + 1: end, :);

    % 生成随机索引并打乱训练数据
    train_data = [train_class1; train_class2; train_class3; train_class4];
    idx = randperm(train_n1 + train_n2 + train_n3 + train_n4);
    train_data_shuffled = train_data(idx, :);
    train_label_shuffled = train_label(idx);

    test_data = [test_class1; test_class2; test_class3; test_class4];

    % 求出矩阵X
    produce_problem_MPGSA_dcKFan = problem_4_classification(train_class1, train_class2, train_class3, train_class4, p, mu, false);
    produce_problem_MPGSA_dcKFan_max = produce_problem_MPGSA_dcKFan;

    % Apply the symmetric square root of A using its nonzero eigenpairs.
    [Q,d] = eig(produce_problem_MPGSA_dcKFan.A,'vector');
    eig_tol = n * eps(max(abs(d)));
    if any(d < -eig_tol)
        error('Experiment3:NonPSD', 'The between-class matrix A must be positive semidefinite.');
    end
    Q = Q(:,d > eig_tol);
    weighted_Q = Q .* sqrt(d(d > eig_tol))';
    Ahalf = @(Y) weighted_Q * (Q' * Y);

    fid = 1;
    fprintf(fid,'---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------\n');
    fprintf(fid,' Alg      *********     Iter ************  Fval ********** Cputime ****** Sparsity *********** LineSearch ******* SSN_num ********** ||V||_F *** SSN_inexact_num *** lines_inexact_num\n');

    MPGSA_dcKFan_option = set_option(produce_problem_MPGSA_dcKFan, 'MPGSA_dcKFan');
    MPGSA_dcKFan_max_option = set_option(produce_problem_MPGSA_dcKFan_max, 'MPGSA_dcKFan_max');
    MPGSA_dcKFan_option.K = K;
    MPGSA_dcKFan_max_option.K = K;
    MPGSA_dcKFan_option.Ahalf = Ahalf;
    MPGSA_dcKFan_max_option.Ahalf = Ahalf;
    MPGSA_dcKFan_option.t = t;
    MPGSA_dcKFan_max_option.t = t;
    MPGSA_dcKFan_max_option.eta = eta;

    [MPGSA_dcKFan_output, flag_succ.MPGSA_dcKFan] = algo_MPGSA_dcKFan_nonsmooth(MPGSA_dcKFan_option);
    [MPGSA_dcKFan_max_output, flag_succ.MPGSA_dcKFan_max] = algo_MPGSA_dcKFan_max_nonsmooth(MPGSA_dcKFan_max_option);

    MPGSA_dcKFan.F(trial_id) = MPGSA_dcKFan_output.fval;   MPGSA_dcKFan.iter(trial_id) = MPGSA_dcKFan_output.iter;
    MPGSA_dcKFan.times(trial_id) = MPGSA_dcKFan_output.time;   MPGSA_dcKFan.sparse(trial_id) = MPGSA_dcKFan_output.spar;
    MPGSA_dcKFan_X = MPGSA_dcKFan_output.X;

    MPGSA_dcKFan_max.F(trial_id) = MPGSA_dcKFan_max_output.fval;   MPGSA_dcKFan_max.iter(trial_id) = MPGSA_dcKFan_max_output.iter;
    MPGSA_dcKFan_max.times(trial_id) = MPGSA_dcKFan_max_output.time;   MPGSA_dcKFan_max.sparse(trial_id) = MPGSA_dcKFan_max_output.spar;
    MPGSA_dcKFan_max_X = MPGSA_dcKFan_max_output.X;

    %给数据集降维
    train_data_MPGSA_dcKFan_shuffled = train_data_shuffled * MPGSA_dcKFan_X;
    train_data_MPGSA_dcKFan_max_shuffled = train_data_shuffled * MPGSA_dcKFan_max_X;

    %SVM
    % 训练模型
    model_MPGSA_dcKFan = svmtrain(train_label_shuffled, train_data_MPGSA_dcKFan_shuffled, '-s 0 -t 0 -c 1 -b 1 -q');
    model_MPGSA_dcKFan_max = svmtrain(train_label_shuffled, train_data_MPGSA_dcKFan_max_shuffled, '-s 0 -t 0 -c 1 -b 1 -q');

    % 测试模型并直接获取准确率
    test_data_MPGSA_dcKFan = test_data * MPGSA_dcKFan_X;
    test_data_MPGSA_dcKFan_max = test_data * MPGSA_dcKFan_max_X;

    [~, accuracy_MPGSA_dcKFan1, ~] = svmpredict(test_label, test_data_MPGSA_dcKFan, model_MPGSA_dcKFan, '-b 1 -q');
    [~, accuracy_MPGSA_dcKFan_max1, ~] = svmpredict(test_label, test_data_MPGSA_dcKFan_max, model_MPGSA_dcKFan_max, '-b 1 -q');

    % 保存准确率到指定索引
    accuracy_MPGSA_dcKFan(trial_id) = accuracy_MPGSA_dcKFan1(1); % 将准确率百分比保存在指定的索引处
    accuracy_MPGSA_dcKFan_max(trial_id) = accuracy_MPGSA_dcKFan_max1(1);

end
average_accuracy_MPGSA_dcKFan = mean(accuracy_MPGSA_dcKFan)
average_accuracy_MPGSA_dcKFan_max = mean(accuracy_MPGSA_dcKFan_max)

id_n = 1;
% iter
iter.MPGSA_dcKFan(id_n) = mean(MPGSA_dcKFan.iter);
iter.MPGSA_dcKFan_max(id_n) = mean(MPGSA_dcKFan_max.iter);

% fval
Fval.MPGSA_dcKFan(id_n) = mean(MPGSA_dcKFan.F);
Fval.MPGSA_dcKFan_max(id_n) = mean(MPGSA_dcKFan_max.F);


% time
time.MPGSA_dcKFan(id_n) = mean(MPGSA_dcKFan.times);
time.MPGSA_dcKFan_max(id_n) = mean(MPGSA_dcKFan_max.times);



% sparsity
sparsity.MPGSA_dcKFan(id_n) = mean(MPGSA_dcKFan.sparse);
sparsity.MPGSA_dcKFan_max(id_n) = mean(MPGSA_dcKFan_max.sparse);

%% print out the average result
fid = 1;

fprintf(fid,'---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------\n');
fprintf(fid,' Alg      *********     Iter ************  Fval ********** Cputime ****** Sparsity ***********\n');
print_format = 'MPGSA_dcKFan:        %5.3f          %5.6e          %5.4f         %5.6f          \n';
fprintf(fid,print_format, iter.MPGSA_dcKFan(id_n), Fval.MPGSA_dcKFan(id_n), time.MPGSA_dcKFan(id_n),sparsity.MPGSA_dcKFan(id_n));
print_format = 'MPGSA_dcKFan_max:    %5.3f          %5.6e          %5.4f         %5.6f            \n';
fprintf(fid,print_format, iter.MPGSA_dcKFan_max(id_n), Fval.MPGSA_dcKFan_max(id_n), time.MPGSA_dcKFan_max(id_n),sparsity.MPGSA_dcKFan_max(id_n));
