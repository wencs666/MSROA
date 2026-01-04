%% Multi-strategy Remora Optimization Algorithm (MSROA) for Color Multi-Threshold Image Segmentation
%
% Paper Title: Multi-strategy Remora Optimization Algorithm for Color Multi-Threshold Image Segmentation
%
% Authors: 
%   Heming Jia †, Changsheng Wen †,*, Honghua Rao, Laith Abualigah, Mahmoud Abdel-salam
%
%   † Equal Contribution
%   * Corresponding Author: Changsheng Wen
%
% Description:
%   This script implements the MSROA algorithm to perform multi-level thresholding 
%   on color (RGB) images. It processes each channel independently and evaluates 
%   segmentation quality using PSNR, SSIM, FSIM, QILV, EPI, and HPSI.
%
% -------------------------------------------------------------------------

clear all
clc
close all

%% 1. Initialization and Image Loading
% Define image index and path
img_index = 12;  % Change this number to select different images
img_path = sprintf('..\\img\\%d.jpg', img_index);

if ~exist(img_path, 'file')
    error(['Image file not found at: ', img_path, '. Please check the path/filename.']);
end

I1 = imread(img_path);

% Algorithm Parameters
level = 16;              % Threshold level (Number of regions = level + 1)
N_PAR = level - 1;       % Number of thresholds to optimize
dim = N_PAR;             % Dimension of the problem

% Optimization Parameters
SearchAgents_no = 20;    % Population size
Max_iteration = 3000 * (level - 1); % Maximum iterations (scaled by complexity)

% Search Space (Gray levels)
lb = 1;     
ub = 256;   

%% 2. Processing Red (R) Channel
fprintf('Processing Red Channel...\n');
I = I1(:,:,1);           % Extract Red component
[n_countR, ~] = imhist(I); 
Nt = size(I,1) * size(I,2); 

% Calculate Probability Distribution (R)
probR = zeros(1, 256);
for i = 1:ub
    probR(i) = n_countR(i) / Nt;
end

% Calculate Mean Gray Level (R)
mau_t = 0;
for i = 1:256
    mau_t = mau_t + (i * probR(i));
end

tic % Start timer
% Call MSROA Function
[Best_score1, Best_pos1, Convergence_curve_R] = MSROA(SearchAgents_no, Max_iteration, lb, ub, dim, probR, mau_t);
time_R = toc;

% Generate Result (R)
gBestR = sort(Best_pos1);        % Sort thresholds
Iout1 = imageGRAY(I, gBestR);    % Apply segmentation
Iout1 = double(Iout1);
I_double = double(I);

% Metrics (R)
P1 = PSNR(I_double, Iout1);
F1 = FSIM(I_double, Iout1);
S1 = SSIM(I_double, Iout1);
Q1 = QILV(I_double, Iout1, 0);

%% 3. Processing Green (G) Channel
fprintf('Processing Green Channel...\n');
I = I1(:,:,2);               % Extract Green component
[n_countG, ~] = imhist(I);   

% Calculate Probability Distribution (G)
probG = zeros(1, 256);
for i = 1:ub
    probG(i) = n_countG(i) / Nt;
end

% Calculate Mean Gray Level (G) - Critical for Otsu
mau_t = 0;
for i = 1:256
    mau_t = mau_t + (i * probG(i));
end

% Call MSROA Function
[Best_score2, Best_pos2, Convergence_curve_G] = MSROA(SearchAgents_no, Max_iteration, lb, ub, dim, probG, mau_t);

% Generate Result (G)
gBestG = sort(Best_pos2);
Iout2 = imageGRAY(I, gBestG);
Iout2 = double(Iout2);
I_double = double(I);

% Metrics (G)
P2 = PSNR(I_double, Iout2);
F2 = FSIM(I_double, Iout2);
S2 = SSIM(I_double, Iout2);
Q2 = QILV(I_double, Iout2, 0);

%% 4. Processing Blue (B) Channel
fprintf('Processing Blue Channel...\n');
I = I1(:,:,3);               % Extract Blue component
[n_countB, ~] = imhist(I);      

% Calculate Probability Distribution (B)
probB = zeros(1, 256);
for i = 1:ub
    probB(i) = n_countB(i) / Nt;
end

% Calculate Mean Gray Level (B)
mau_t = 0;
for i = 1:256
    mau_t = mau_t + (i * probB(i));
end

% Call MSROA Function
[Best_score3, Best_pos3, Convergence_curve_B] = MSROA(SearchAgents_no, Max_iteration, lb, ub, dim, probB, mau_t);

% Generate Result (B)
gBestB = sort(Best_pos3);
Iout3 = imageGRAY(I, gBestB);
Iout3 = double(Iout3);
I_double = double(I);

% Metrics (B)
P3 = PSNR(I_double, Iout3);
F3 = FSIM(I_double, Iout3);
S3 = SSIM(I_double, Iout3);
Q3 = QILV(I_double, Iout3, 0);

%% 5. Final Reconstruction and Output
fprintf('Merging channels and calculating final metrics...\n');

% Merge R, G, B to form color image
Iout = uint8(cat(3, Iout1, Iout2, Iout3));

% Calculate Average Metrics
S = (S1 + S2 + S3) / 3;
P = (P1 + P2 + P3) / 3;
F = (F1 + F2 + F3) / 3;
Q = (Q1 + Q2 + Q3) / 3;
Convergence_curve = (Convergence_curve_R + Convergence_curve_G + Convergence_curve_B) / 3;

% Calculate Full-Image Metrics (EPI, HPSI)
% Using try-catch to prevent errors if functions are missing
try
    E = EPI(I1, Iout);
    H = HPSI(I1, Iout);
catch
    E = NaN; 
    H = NaN;
    warning('EPI or HPSI function not found. Skipping these metrics.');
end

% Display Results to Console
disp('------------------------------------------------');
disp(['Processing Image: ' num2str(img_index) '.jpg | Level: ' num2str(level)]);
disp(['The PSNR value by MSROA is ', num2str(P)]);
disp(['The SSIM value by MSROA is ', num2str(S)]);
disp(['The FSIM value by MSROA is ', num2str(F)]);
disp(['The QILV value by MSROA is ', num2str(Q)]);
disp(['The EPI  value by MSROA is ', num2str(E)]);
disp(['The HPSI value by MSROA is ', num2str(H)]);
disp('------------------------------------------------');

% Visualization
figure('Name', 'Segmentation Result', 'NumberTitle', 'off');
imshow(Iout); 
title(['Segmented Image (MSROA, K=' num2str(dim) ')']);

% Optional: Show Convergence Curve
% figure; plot(Convergence_curve); title('Average Convergence');