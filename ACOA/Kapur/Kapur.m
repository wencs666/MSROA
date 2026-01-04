function [Convergence_curve,S,P,F,E,H,Q,T,gBestR,gBestR2,gBestR3]  =Kapur(I1,level,SearchAgents_no,Max_iteration,Aobj)

I = I1(:,:,1);           %提取RGB图像中的红色分量R
[n_countR, ~] = imhist(I1(:,:,1));   %R分量的灰度直方图  
Nt = size(I,1) * size(I,2);          %R分量图像大小（像素）
%%
lb = 1;     %最小灰度级
ub = 256;   %最大灰度级
for i = 1:ub
    probR(i) = n_countR(i) / Nt;     %计算各灰度级概率（出现某灰度级的像素数量除以总像素数）
end
mau_t= 0;
for i = 1:256
    mau_t = mau_t + (i*probR(i));%整幅图片平均灰度Σi*Pi
end

%假如有N个阈值，则分割图像具有N+1个颜色等级
N_PAR = level - 1;   %图像阈值个数
dim = N_PAR;          %维数
%% GSMVO算法寻优

tic
% 调用GSMVO函数，计算适应度值
[Best_score1,Best_pos1,Convergence_curve_R] = Aobj(SearchAgents_no,Max_iteration,lb,ub,dim,probR,mau_t);
toc
T=toc;
%% 输出R分量处理结果
gBestR = sort(Best_pos1);        %对得到的最优阈值按升序排序
Iout1 = imageGRAY(I,gBestR);    %调用imageGRAY函数
Iout1 = double(Iout1);
I = double(I);
P1 = PSNR(I,Iout1) ;
F1 = FSIM(I,Iout1);
S1 = SSIM(I,Iout1);
Q1 = QILV(I,Iout1,0);
% display(['The SSIM1 value by GSMVO is ', num2str(s1)]);
%% 处理RGB图像的G分量
I = I1(:,:,2);               %提取RGB图像中的绿色分量G
[n_countG, ~] = imhist(I);   %G分量的灰度直方图 
Nt = size(I,1) * size(I,2);  %G分量图像大小（像素）
lb = 1;      %最小灰度级
ub = 256;    %最大灰度级
for i = 1:ub
    probG(i) = n_countG(i) / Nt;     %计算各灰度级概率（出现某灰度级的像素数量除以总像素数）
end
% 调用GSMVO函数，计算适应度值
[Best_score2,Best_pos2,Convergence_curve_G] = Aobj(SearchAgents_no,Max_iteration,lb,ub,dim,probG,mau_t);
gBestR2 = sort(Best_pos2);        %对得到的最优阈值按升序排序
Iout2 = imageGRAY(I,gBestR2);     %调用imageGRAY函数
Iout2 = double(Iout2);
I = double(I);
P2 = PSNR(I,Iout2) ;
F2 = FSIM(I,Iout2);
S2 = SSIM(I,Iout2);
Q2 = QILV(I,Iout2,0);
% display(['The SSIM2  value by GSMVO is  ', num2str(s2)]);
%% RGB图像B分量
I = I1(:,:,3);                         %提取RGB图像中的蓝色分量B
[n_countB, ~] = imhist(I);      %B分量的灰度直方图 
Nt = size(I,1) * size(I,2);            %B分量图像大小（像素）
lb = 1;       %最小灰度级  
ub = 256;     %最大灰度级
for i = 1:ub
    probB(i) = n_countB(i) / Nt;        %计算各灰度级概率（出现某灰度级的像素数量除以总像素数）
end
% 调用GSMVO函数，计算适应度值
[Best_score3,Best_pos3,Convergence_curve_B] = Aobj(SearchAgents_no,Max_iteration,lb,ub,dim,probB,mau_t);
gBestR3 = sort(Best_pos3);         %对得到的最优阈值按升序排序
Iout3 = imageGRAY(I,gBestR3);      %调用imageGRAY函数
Iout3 = double(Iout3);
I = double(I);
P3 = PSNR(I,Iout3) ;
F3 = FSIM(I,Iout3);
S3 = SSIM(I,Iout3);
Q3 = QILV(I,Iout3,0);
% display(['The SSIM3 value by GSMVO is ', num2str(s3)]);
%% 输出整个图像彩色分割
Iout = uint8(cat(3,Iout1,Iout2,Iout3));      %合并三个分量
S = (S1 + S2 + S3)/3;
P = (P1 + P2 + P3)/3;
F = (F1 + F2 + F3)/3;
E = EPI(I1,Iout);
H = HPSI(I1,Iout);
Q = (Q1 + Q2 + Q3)/3;
Convergence_curve=(Convergence_curve_R+Convergence_curve_G+Convergence_curve_B)/3;



