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
%   This script demonstrates the application of the MSROA algorithm for multi-level 
%   thresholding color image segmentation. It performs the following steps:
%   1. Reads a color image and separates it into R, G, and B channels.
%   2. Calculates the histogram and probability distribution for each channel.
%   3. Optimizes thresholds for each channel independently using MSROA.
%   4. Reconstructs the segmented image and calculates quality metrics 
%      (PSNR, SSIM, FSIM, QILV, EPI, HPSI).
%
% Usage:
%   Ensure 'MSROA.m', 'imageGRAY.m', and metric functions are in the path.
% -------------------------------------------------------------------------

clear all
clc
close all

%% 1. Initialization and Parameter Setup
% Load test image
% Note: Adjust the path below to your local image directory
img_path = '..\img\12.jpg'; 

if ~exist(img_path, 'file')
    error(['Image file not found at: ', img_path, '. Please check the path.']);
end

I1 = imread(img_path);

% Algorithm Parameters
level = 16;              % Threshold level (Number of regions = level + 1)
SearchAgents_no = 20;    % Population size (Number of search agents)
Max_iteration = 3000;    % Maximum number of iterations
                         % Note: Adjusted from original 3000*(level-1) for testing. 
                         % Restore if needed based on paper logic.

N_PAR = level - 1;       % Number of thresholds to be optimized
dim = N_PAR;             % Dimension of the problem

% Search space boundaries (Gray levels 1 to 256)
lb = 1;     
ub = 256;   

%% 2. Processing Red (R) Component
fprintf('Processing Red Channel...\n');
I = I1(:,:,1);           % Extract Red component
[n_countR, ~] = imhist(I1(:,:,1));   % Histogram of R component
Nt = size(I,1) * size(I,2);          % Total number of pixels

% Probability distribution calculation
probR = zeros(1, 256);
for i = 1:ub
    probR(i) = n_countR(i) / Nt;     % Probability of each gray level
end

% Calculate mean gray level
mau_t = 0;
for i = 1:256
    mau_t = mau_t + (i * probR(i));
end

tic % Start timer
% Run MSROA Optimization for Red Channel
[Best_score1, Best_pos1, Convergence_curve_R] = MSROA(SearchAgents_no, Max_iteration, lb, ub, dim, probR, mau_t);
time_R = toc;

% Generate Segmented Red Channel
gBestR = sort(Best_pos1);        % Sort thresholds in ascending order
Iout1 = imageGRAY(I, gBestR);    % Apply thresholds
Iout1 = double(Iout1);
I_double = double(I);

% Calculate Metrics for Red
P1 = PSNR(I_double, Iout1);
F1 = FSIM(I_double, Iout1);
S1 = SSIM(I_double, Iout1);
Q1 = QILV(I_double, Iout1, 0);

%% 3. Processing Green (G) Component
fprintf('Processing Green Channel...\n');
I = I1(:,:,2);               % Extract Green component
[n_countG, ~] = imhist(I);   % Histogram of G component

% Probability distribution calculation
probG = zeros(1, 256);
for i = 1:ub
    probG(i) = n_countG(i) / Nt;
end

% Run MSROA Optimization for Green Channel
[Best_score2, Best_pos2, Convergence_curve_G] = MSROA(SearchAgents_no, Max_iteration, lb, ub, dim, probG, mau_t);

% Generate Segmented Green Channel
gBestG = sort(Best_pos2);
Iout2 = imageGRAY(I, gBestG);
Iout2 = double(Iout2);
I_double = double(I);

% Calculate Metrics for Green
P2 = PSNR(I_double, Iout2);
F2 = FSIM(I_double, Iout2);
S2 = SSIM(I_double, Iout2);
Q2 = QILV(I_double, Iout2, 0);

%% 4. Processing Blue (B) Component
fprintf('Processing Blue Channel...\n');
I = I1(:,:,3);               % Extract Blue component
[n_countB, ~] = imhist(I);   % Histogram of B component

% Probability distribution calculation
probB = zeros(1, 256);
for i = 1:ub
    probB(i) = n_countB(i) / Nt;
end

% Run MSROA Optimization for Blue Channel
[Best_score3, Best_pos3, Convergence_curve_B] = MSROA(SearchAgents_no, Max_iteration, lb, ub, dim, probB, mau_t);

% Generate Segmented Blue Channel
gBestB = sort(Best_pos3);
Iout3 = imageGRAY(I, gBestB);
Iout3 = double(Iout3);
I_double = double(I);

% Calculate Metrics for Blue
P3 = PSNR(I_double, Iout3);
F3 = FSIM(I_double, Iout3);
S3 = SSIM(I_double, Iout3);
Q3 = QILV(I_double, Iout3, 0);

%% 5. Final Reconstruction and Evaluation
fprintf('Constructing Final Image and Calculating Overall Metrics...\n');

% Merge channels to form the color segmented image
Iout = uint8(cat(3, Iout1, Iout2, Iout3)); 

% Calculate Average Metrics (across R, G, B)
S = (S1 + S2 + S3) / 3;
P = (P1 + P2 + P3) / 3;
F = (F1 + F2 + F3) / 3;
Q = (Q1 + Q2 + Q3) / 3;
Convergence_curve = (Convergence_curve_R + Convergence_curve_G + Convergence_curve_B) / 3;

% Calculate Full-Image Metrics (EPI and HPSI)
% Try-Catch block ensures script doesn't fail if these specific functions are missing
try
    E = EPI(I1, Iout);
    H = HPSI(I1, Iout);
catch
    warning('EPI or HPSI function not found or failed. Setting values to NaN.');
    E = NaN; 
    H = NaN;
end

%% 6. Display Results
fprintf('\n================================================\n');
fprintf('  MSROA Segmentation Results (Level K = %d)\n', dim);
fprintf('================================================\n');
fprintf('  PSNR : %.4f\n', P);
fprintf('  SSIM : %.4f\n', S);
fprintf('  FSIM : %.4f\n', F);
fprintf('  QILV : %.4f\n', Q);
fprintf('  EPI  : %.4f\n', E);
fprintf('  HPSI : %.4f\n', H);
fprintf('================================================\n');

% Visualization
figure('Name', ['Segmentation Result K=' num2str(dim)], 'NumberTitle', 'off');

subplot(1, 2, 1); 
imshow(I1); 
title('Original Image');

subplot(1, 2, 2); 
imshow(Iout); 
title(['Segmented Image (MSROA, K=' num2str(dim) ')']);

% Optional: Plot Convergence Curve
% figure('Name', 'Convergence Curve');
% plot(Convergence_curve, 'LineWidth', 2);
% title('Average Convergence Curve');
% xlabel('Iteration');
% ylabel('Fitness');
% grid on;