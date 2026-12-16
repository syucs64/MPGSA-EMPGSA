function [out] = v_norm(vectorX,v,flag)
%V_NORM 此处显示有关此函数的摘要
%   此处显示详细说明
    out = zeros(size(vectorX));
    if flag == 1
        for i=1:size(vectorX)
            out(i) = vectorX(i)/v - 1;
        end
    elseif flag == 2
        for i=1:size(vectorX)
            out(i) = -vectorX(i)/v - 1;
        end
    else
        for i=1:size(vectorX)
            if vectorX(i) >= v
                out(i) = vectorX(i)/v - 1;
            elseif vectorX <= -v
                out(i) = -vectorX(i)/v - 1;
            else
                out(i) = 0;
            end
        end
    end
end

