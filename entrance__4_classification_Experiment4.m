clc; clear; close all;
warning('off', 'all');
% add the path 
addpath ./misc
addpath ./SSN_subproblem
addpath ./matrix_produce
addpath ./algo_IO
addpath ./algorithm
addpath ./algo_IO/normal/
addpath ./algo_IO/dc_KyFan/
addpath ./toolbox/OptM/
addpath ./toolbox/manopt/manopt/tools/
addpath ./toolbox/manopt/manopt/manifolds/stiefel/
addpath ./libsvm-3.33/matlab/
addpath ./sparseLDA_v2/SpaSM/
addpath ./sparseLDA_v2/
addpath ./algorithm/normal/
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
mu = 0.05;
K = 50;
eta = 1e-8;
stop = -50; % l1-norm. negative: number of vars in LARS-EN
lambda = 1e-6; % l2-norm
maxiter = 10000; % max iter in SDCA alg.
N = 1;
N = 50;

accuracy_MPGSA_dcKFan = zeros(N, 1);
accuracy_MPGSA_dcKFan_max = zeros(N, 1);
accuracy_almssn1 = zeros(N, 1);
accuracy_almssn2 = zeros(N, 1);
accuracy_origin = zeros(N, 1);
accuracy_MPGSA = zeros(N, 1);
accuracy_SDA = zeros(N, 1);


for test_id = 1:N
    disp(test_id);
    %test_id = 14;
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
    para.id = test_id;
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

    %train_data_shuffled = train_data;
    %train_label_shuffled = train_label;
    
    test_data = [test_class1; test_class2; test_class3; test_class4];

    %生成SDA算法需要的矩阵X和Y
    Xtr = train_data;
    
    Ytr = zeros(train_n1 + train_n2 + train_n3 + train_n4, 4);
    Ytr(1: train_n1, 1) = 1;
    Ytr(train_n1 + 1: train_n1 + train_n2, 2) = 1;
    Ytr(train_n1 + train_n2 + 1: train_n1 + train_n2 + train_n3, 3) = 1;
    Ytr(train_n1 + train_n2 + train_n3 + 1: end, 4) = 1;
    
    
    
    % 求出矩阵X
    produce_problem_MPGSA_dcKFan = problem_4_classification(train_class1, train_class2, train_class3, train_class4, p, mu, false);
    produce_problem_MPGSA_dcKFan_max = produce_problem_MPGSA_dcKFan;
    produce_problem_MPGSA = produce_problem_MPGSA_dcKFan;
    produce_problem_almssn1 = produce_problem_MPGSA_dcKFan;
    
    
    % 为每一种算法设置正则化参数mu

    produce_problem_MPGSA_dcKFan.mu = 0.22;
    produce_problem_MPGSA_dcKFan_max.mu = 0.22;
    produce_problem_MPGSA.mu = 0.21;
    produce_problem_almssn1.mu = 0.21;
    
    fid = 1;
    fprintf(fid,'-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------\n');
    fprintf(fid,' Alg      *****************     Iter ************  Fval ********** Cputime ****** Sparsity *********** LineSearch ********** ||V||_F ******* SSN_num *** SSN_inexact_num *** lines_inexact_num\n');
    MPGSA_dcKFan_option = set_option(produce_problem_MPGSA_dcKFan, 'MPGSA_dcKFan');
    MPGSA_dcKFan_max_option = set_option(produce_problem_MPGSA_dcKFan_max, 'MPGSA_dcKFan_max');
    MPGSA_option = set_option(produce_problem_MPGSA, 'MPGSA');
    MPGSA_dcKFan_option.K = K;
    MPGSA_dcKFan_max_option.K = K;
    MPGSA_dcKFan_max_option.eta = eta;
    %{
    MPGSA_dcKFan_option.mu = 1e-30;
    [MPGSA_dcKFan_output, flag_succ.MPGSA_dcKFan] = algo_MPGSA_dcKFan(MPGSA_dcKFan_option);
    MPGSA_dcKFan_option.mu = 0.22; MPGSA_dcKFan_option.phi_init = MPGSA_dcKFan_output.X;
    MPGSA_dcKFan_max_option.phi_init = MPGSA_dcKFan_output.X;
    %}
    [MPGSA_dcKFan_output, flag_succ.MPGSA_dcKFan] = algo_MPGSA_dcKFan(MPGSA_dcKFan_option);
    [MPGSA_dcKFan_max_output, flag_succ.MPGSA_dcKFan_max] = algo_MPGSA_dcKFan_max(MPGSA_dcKFan_max_option);

    fprintf(fid,'---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------\n');
    fprintf(fid,' Alg      *********     Iter ************  Fval ********** Cputime ****** Sparsity *********** LineSearch ******* SSN_num ********** ||V||_F *** SSN_inexact_num *** lines_inexact_num\n');

    [MPGSA_output, flag_succ.MPGSA] = algo_IO_normal(MPGSA_option , 'MPGSA');
    
    MPGSA_X = MPGSA_output.X;
    MPGSA.F(test_id) = MPGSA_output.fval;   
    MPGSA.iter(test_id) = MPGSA_output.iter;
    MPGSA.times(test_id) = MPGSA_output.time;   
    MPGSA.sparse(test_id) = MPGSA_output.spar;  

    MPGSA_dcKFan.F(test_id) = MPGSA_dcKFan_output.fval;   MPGSA_dcKFan.iter(test_id) = MPGSA_dcKFan_output.iter;
    MPGSA_dcKFan.times(test_id) = MPGSA_dcKFan_output.time;   MPGSA_dcKFan.sparse(test_id) = MPGSA_dcKFan_output.spar;
    MPGSA_dcKFan_X = MPGSA_dcKFan_output.X;


    MPGSA_dcKFan_max.F(test_id) = MPGSA_dcKFan_max_output.fval;   MPGSA_dcKFan_max.iter(test_id) = MPGSA_dcKFan_max_output.iter;
    MPGSA_dcKFan_max.times(test_id) = MPGSA_dcKFan_max_output.time;   MPGSA_dcKFan_max.sparse(test_id) = MPGSA_dcKFan_max_output.spar;  
    MPGSA_dcKFan_max_X = MPGSA_dcKFan_max_output.X;
    

    F = MPGSA_output.fvals;
    almssn1_option = set_option(produce_problem_almssn1, 'almssn_1', F);
    almssn2_option = set_option(produce_problem_almssn1, 'almssn_2', F);
    [almssn1_output, flag.succ.almssn1] = algo_IO_normal(almssn1_option,'almssn');
    [almssn2_output, flag.succ.almssn2] = algo_IO_normal(almssn2_option,'almssn');

   
    almssn1.F(test_id) = almssn1_output.fval;   
    almssn1.iter(test_id) = almssn1_output.iteration;
    almssn1.times(test_id) = almssn1_output.time;   
    almssn1.sparse(test_id) = almssn1_output.spar;  
    almssn1_X = almssn1_output.X;

    almssn2.F(test_id) = almssn2_output.fval;   
    almssn2.iter(test_id) = almssn2_output.iteration;
    almssn2.times(test_id) = almssn2_output.time;   
    almssn2.sparse(test_id) = almssn2_output.spar;  
    almssn2_X = almssn2_output.X;

    %[SDA_X, theta] = slda(Xtr, Ytr, lambda, stop, p, maxiter, 1e-6,0);

    %return;
    %给数据集降维
    train_data_MPGSA_dcKFan_shuffled = train_data_shuffled * MPGSA_dcKFan_X;
    train_data_MPGSA_dcKFan_max_shuffled = train_data_shuffled * MPGSA_dcKFan_max_X;
    train_data_almssn1_shuffled = train_data_shuffled * almssn1_X;
    train_data_almssn2_shuffled = train_data_shuffled * almssn2_X;
    train_data_MPGSA_shuffled = train_data_shuffled * MPGSA_X;
    %train_data_SDA = train_data_shuffled * SDA_X;
    

    %SVM
    % 训练模型
    %model_origin = svmtrain(train_label_shuffled, train_data_shuffled, '-s 0 -t 0 -c 1 -b 1 -q');
    model_MPGSA_dcKFan = svmtrain(train_label_shuffled, train_data_MPGSA_dcKFan_shuffled, '-s 0 -t 0 -c 1 -b 1 -q');
    model_MPGSA_dcKFan_max = svmtrain(train_label_shuffled, train_data_MPGSA_dcKFan_max_shuffled, '-s 0 -t 0 -c 1 -b 1 -q');
    model_almssn1 = svmtrain(train_label_shuffled, train_data_almssn1_shuffled, '-s 0 -t 0 -c 1 -b 1 -q');
    model_almssn2 = svmtrain(train_label_shuffled, train_data_almssn2_shuffled, '-s 0 -t 0 -c 1 -b 1 -q');
    model_MPGSA = svmtrain(train_label_shuffled, train_data_MPGSA_shuffled, '-s 0 -t 0 -c 1 -b 1 -q');
    %model_SDA = svmtrain(train_label_shuffled, train_data_SDA, '-s 0 -t 0 -c 1 -b 1 -q');
    
    % 测试模型并直接获取准确率
    test_data_MPGSA_dcKFan = test_data * MPGSA_dcKFan_X;
    test_data_MPGSA_dcKFan_max = test_data * MPGSA_dcKFan_max_X;
    test_data_almssn1 = test_data * almssn1_X;
    test_data_almssn2 = test_data * almssn2_X;
    test_data_MPGSA = test_data * MPGSA_X;
    %test_data_SDA = test_data * SDA_X;

    %[~, accuracy_origin1, ~] = svmpredict(test_label, test_data, model_origin, '-b 1 -q');
    [~, accuracy_MPGSA_dcKFan1, ~] = svmpredict(test_label, test_data_MPGSA_dcKFan, model_MPGSA_dcKFan, '-b 1 -q');
    [~, accuracy_MPGSA_dcKFan_max1, ~] = svmpredict(test_label, test_data_MPGSA_dcKFan_max, model_MPGSA_dcKFan_max, '-b 1 -q');
    [~, accuracy_almssn11, ~] = svmpredict(test_label, test_data_almssn1, model_almssn1, '-b 1 -q');
    [~, accuracy_almssn21, ~] = svmpredict(test_label, test_data_almssn2, model_almssn2, '-b 1 -q');
    [~, accuracy_MPGSA1, ~] = svmpredict(test_label, test_data_MPGSA , model_MPGSA, '-b 1 -q');
    %[~, accuracy_SDA1, ~] = svmpredict(test_label, test_data_SDA , model_SDA, '-b 1 -q');
    
    
    % 保存准确率到指定索引
    %accuracy_origin(test_id) = accuracy_origin1(1);
    accuracy_MPGSA_dcKFan(test_id) = accuracy_MPGSA_dcKFan1(1); % 将准确率百分比保存在指定的索引处
    accuracy_MPGSA_dcKFan_max(test_id) = accuracy_MPGSA_dcKFan_max1(1);
    accuracy_almssn1(test_id) = accuracy_almssn11(1);
    accuracy_almssn2(test_id) = accuracy_almssn21(1);
    accuracy_MPGSA(test_id) = accuracy_MPGSA1(1);
    %accuracy_SDA(test_id) = accuracy_SDA1(1);
    

end
%average_accuracy_origin = mean(accuracy_origin)
average_accuracy_MPGSA = mean(accuracy_MPGSA)
average_accuracy_almssn1 = mean(accuracy_almssn1)
average_accuracy_almssn2 = mean(accuracy_almssn2)
average_accuracy_MPGSA_dcKFan = mean(accuracy_MPGSA_dcKFan)
average_accuracy_MPGSA_dcKFan_max = mean(accuracy_MPGSA_dcKFan_max)
%average_accuracy_SDA = mean(accuracy_SDA)


id_n = 1;
% iter
iter.MPGSA(id_n) =  mean(MPGSA.iter);
iter.almssn1(id_n) = mean(almssn1.iter);
iter.almssn2(id_n) = mean(almssn2.iter);
iter.MPGSA_dcKFan(id_n) = mean(MPGSA_dcKFan.iter);
iter.MPGSA_dcKFan_max(id_n) = mean(MPGSA_dcKFan_max.iter);

% fval
Fval.MPGSA(id_n) = mean(MPGSA.F);
Fval.almssn1(id_n) = mean(almssn1.F);
Fval.almssn2(id_n) = mean(almssn2.F);
Fval.MPGSA_dcKFan(id_n) = mean(MPGSA_dcKFan.F);
Fval.MPGSA_dcKFan_max(id_n) = mean(MPGSA_dcKFan_max.F);


% time
time.MPGSA(id_n) = mean(MPGSA.times);
time.almssn1(id_n) = mean(almssn1.times);
time.almssn2(id_n) = mean(almssn2.times);
time.MPGSA_dcKFan(id_n) = mean(MPGSA_dcKFan.times);
time.MPGSA_dcKFan_max(id_n) = mean(MPGSA_dcKFan_max.times);



% sparsity
sparsity.MPGSA(id_n) = mean(MPGSA.sparse);
sparsity.almssn1(id_n) = mean(almssn1.sparse);
sparsity.almssn2(id_n) = mean(almssn2.sparse);
sparsity.MPGSA_dcKFan(id_n) = mean(MPGSA_dcKFan.sparse);
sparsity.MPGSA_dcKFan_max(id_n) = mean(MPGSA_dcKFan_max.sparse);





%% print out the average result
fid = 1;

fprintf(fid,'---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------\n');
fprintf(fid,' Alg      *********     Iter ************  Fval ********** Cputime ****** Sparsity ***********\n');
print_format = 'MPGSA:               %5.3f          %5.6e          %5.4f         %5.6f           \n';
fprintf(fid,print_format, iter.MPGSA(id_n), Fval.MPGSA(id_n), time.MPGSA(id_n),sparsity.MPGSA(id_n));
print_format = 'Lsq-I:               %5.3f          %5.6e          %5.4f      %5.6f     \n';
fprintf(fid,print_format, iter.almssn1(id_n), Fval.almssn1(id_n), time.almssn1(id_n),sparsity.almssn1(id_n));
print_format = 'Lsq-II:              %5.3f          %5.6e          %5.4f       %5.6f           \n';
fprintf(fid,print_format, iter.almssn2(id_n), Fval.almssn2(id_n), time.almssn2(id_n),sparsity.almssn2(id_n));
print_format = 'MPGSA_dcKFan:        %5.3f          %5.6e          %5.4f         %5.6f          \n';
fprintf(fid,print_format, iter.MPGSA_dcKFan(id_n), Fval.MPGSA_dcKFan(id_n), time.MPGSA_dcKFan(id_n),sparsity.MPGSA_dcKFan(id_n));
print_format = 'MPGSA_dcKFan_max:    %5.3f          %5.6e          %5.4f         %5.6f            \n';
fprintf(fid,print_format, iter.MPGSA_dcKFan_max(id_n), Fval.MPGSA_dcKFan_max(id_n), time.MPGSA_dcKFan_max(id_n),sparsity.MPGSA_dcKFan_max(id_n));


