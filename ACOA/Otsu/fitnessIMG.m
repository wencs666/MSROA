

function fitR  = fitnessIMG(Lmax, level, xR, probR)


        fitR = sum(probR(1:xR(:,1))) * (sum((1:xR(:,1)) .* probR(1:xR(:,1)) / sum(probR(1:xR))) - sum((1:Lmax) .* probR(1:Lmax)) ) ^ 2;
        for jlevel = 2:level - 1
            fitR = fitR + sum(probR(xR(:,jlevel - 1) + 1:xR(:,jlevel))) * (sum((xR(:,jlevel - 1) + 1:xR(:,jlevel)) .* probR(xR(:,jlevel - 1) + 1:xR(:,jlevel)) / sum(probR(xR(:,jlevel - 1) + 1:xR(:,jlevel)))) - sum((1:Lmax) .* probR(1:Lmax))) ^ 2;
        end
        fitR = fitR + sum(probR(xR(:,level-1) + 1:Lmax)) * (sum((xR(:,level - 1) + 1:Lmax) .* probR(xR(:,level - 1) + 1:Lmax) / sum(probR(xR(:,level - 1) + 1:Lmax))) - sum((1:Lmax) .* probR(1:Lmax))) ^ 2;



