function flag = judgePositiveM(M)
%% Algorithm input and output
%  * input: 
%     * M : matrix
%  * output
%     * flag == 2 : Positive matrix.
%     * flag == 1 : Semi-Positive matrix.
%     * flag == 0 : Negative matrix.

    d = eig(M);
    judgeFlag = all(d > 0);
    if judgeFlag >= 0
        if judgeFlag > 0
            flag = 2;
        else
            flag = 1;
        end
    else
        flag = 0;
    end
end

