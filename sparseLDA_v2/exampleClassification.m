clc; clear; close all;
warning('off', 'all');

addpath ./SpaSM/
addpath ../matrix_produce/

train_n1 = 500;
train_n2 = 500;
test_n1 = 500;
test_n2 = 500;
n = 500;
p = 5;
stop = [-40]; % l1-norm. negative: number of vars in LARS-EN
lambda = 1e-6; % l2-norm

maxiter = 10000; % max iter in SDCA alg.
N = 20;
accuracy_SDA = zeros(N, 1);
accuracy_origin = zeros(N, 1);

for test_id = 1:N
    %设置标签
    train_label = zeros(train_n1 + train_n2, 1);
    train_label(train_n1 + 1: end) = 1;
    test_label = zeros(test_n2 + test_n1, 1);
    test_label(test_n1 + 1: end) = 1;
    
     %生成两类数据
    para.n1 = train_n1 + test_n1;
    para.n2 = train_n2 + test_n2;
    para.n = n;
    para.id = test_id;
    data_matrix = produce_twoclasses(para);
    train_class1 = data_matrix.class1(1: train_n1, :);
    train_class2 = data_matrix.class2(1: train_n2, :);
    test_class1 = data_matrix.class1(train_n1 + 1: end, :);
    test_class2 = data_matrix.class2(train_n2 + 1: end, :);
    
    
    % 生成随机索引并打乱训练数据
    train_data = [train_class1; train_class2];
    idx = randperm(train_n1 + train_n2);
    train_data_shuffled = train_data(idx, :);
    train_label_shuffled = train_label(idx);
    test_data = [test_class1; test_class2];
    
    %生成算法需要的矩阵X和Y
    Xtr = [train_class1; train_class2];
    
    Ytr = zeros(train_n1 + train_n2, 2);
    
    Ytr(1: train_n1, 1) = 1;
    Ytr(train_n1 + 1: end, 2) = 1;
    
    [beta, theta] = slda(Xtr, Ytr, lambda, stop, 5,maxiter, 1e-6,1);
    
    
    train_data_SDA = train_data_shuffled * beta;
    
    %logistic回归

    md0 = fitglm(train_data_shuffled, train_label_shuffled, ...
             'Distribution', 'binomial', ...
             'Link', 'logit');

    md = fitglm(train_data_SDA, train_label_shuffled, ...
             'Distribution', 'binomial', ...
             'Link', 'logit');
    
    
    %测试模型
    test_data_SDA = test_data * beta;


    test_pred_pro = predict(md0, test_data);
    test_pred = test_pred_pro > 0.5;

    test_pred_pro_SDA = predict(md, test_data_SDA);
    test_pred_SDA = test_pred_pro_SDA > 0.5;

    %给出准确率
    accuracy_origin(test_id) = mean(test_pred == test_label);
    accuracy_SDA(test_id) = mean(test_label == test_pred_SDA); 
end
average_accuracy_origin = mean(accuracy_origin)
average_accuracy_SDA = mean(accuracy_SDA)