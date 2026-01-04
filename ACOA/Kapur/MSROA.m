function [Best_score, Best_pos, Convergence_curve1] = MSROA(SearchAgents_no, Max_iter, lb, ub, dim, prob, mau_t)
% MSROA: Multi-strategy Remora Optimization Algorithm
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
%   This function implements the MSROA meta-heuristic optimization algorithm.
%   It integrates multiple strategies (WOA, SFO, Random Restart, Elite Learning, etc.)
%   to find optimal thresholds for image segmentation.
%
% Inputs:
%   SearchAgents_no - Number of search agents (Population size)
%   Max_iter        - Maximum number of function evaluations
%   lb, ub          - Lower and Upper bounds of search space
%   dim             - Dimension (Number of thresholds)
%   prob            - Probability distribution of image histogram
%   mau_t           - Mean gray level (Used for Otsu, unused here for Kapur)
%
% Outputs:
%   Best_score      - Best fitness value found
%   Best_pos        - Best threshold positions found
%   Convergence_curve1 - History of best score per evaluation
% -------------------------------------------------------------------------

    %% Initialization
    % Initialize Best position
    Best_pos = zeros(1, dim);
    
    % Initialize Best score
    % Set to -inf for maximization problems (Kapur/Otsu are maximization)
    Best_score = -inf; 
    
    % Initialize the positions of search agents
    Positions = initialization(SearchAgents_no, dim, ub, lb);
    
    % Initialize auxiliary memory
    Positions_attempt = zeros(SearchAgents_no, dim);
    Positions_previous = initialization(SearchAgents_no, dim, ub, lb);
    
    % Convergence curve pre-allocation
    % Note: The buffer is added because 't' increments multiple times per loop
    Convergence_curve = zeros(1, Max_iter + 100); 
    
    fitness = zeros(1, SearchAgents_no);
    H = round(rand(1, SearchAgents_no)); % Strategy selection vector
    t = 0; % Function Evaluation Counter
    
    %% Main Optimization Loop
    while t < Max_iter    
        
        %% 1. Estimation Phase
        for i = 1:size(Positions, 1)
            
            % Boundary detection and repair
            Flag4ub = Positions(i, :) > ub;
            Flag4lb = Positions(i, :) < lb;
            Positions(i, :) = (Positions(i, :) .* (~(Flag4ub + Flag4lb))) + ub .* Flag4ub + lb .* Flag4lb; 
            
            % Calculate objective function
            % Discretize and sort positions to get valid thresholds
            X1 = fix(sort(Positions(i, :)));
            Positions(i, :) = X1;
            
            % Evaluate Fitness (Using Kapur's Entropy)
            fitness(i) = tryKapur(prob, dim, X1); 
            
            t = t + 1;
            
            % Update the Best solution
            if fitness(i) > Best_score 
                Best_score = fitness(i); 
                Best_pos = Positions(i, :);
            end
            
            if t <= Max_iter
                Convergence_curve(t) = Best_score;
            else
                break;
            end
        end
        if t >= Max_iter, break; end

        %% 2. Conjugate Prior Random Restart Strategy
        % Enhances population diversity
        apha = 5 * rand;
        bate = 5 * rand;
        r = betarnd(apha, bate);
        
        if t > r * Max_iter
            [~, I] = sort(fitness);
            % Re-initialize the worse half of the population
            for i = 1:SearchAgents_no
                if I(i) > 0.5 * SearchAgents_no
                     Positions(I(i), :) = lb + (ub - lb) .* rand(1, dim);
                end
            end
        end
        
        %% 3. Update Phase (Strategy Selection)
        for i = 1:size(Positions, 1)     
            if t >= Max_iter, break; end

            a1 = 2 - t * ((2) / Max_iter);    
            r1 = rand();
            
            % --- Host Switching Mechanism ---
            if H(i) == 0  
                % WOA Strategy (Whale Optimization Algorithm)
                a2 = -1 + t * ((-1) / Max_iter); 
                l = (a2 - 1) * rand + 1;
                distance2Leader = abs(Best_pos - Positions(i, :));
                Positions(i, :) = distance2Leader * exp(l) .* cos(l .* 2 * pi) + Best_pos;    
                
            elseif H(i) == 1 
                % SFO Strategy (Sailfish Optimization)
                rand_leader_index = floor(SearchAgents_no * rand() + 1);
                X_rand = Positions(rand_leader_index, :);
                Positions(i, :) = Best_pos - (rand * (Best_pos + X_rand) / 2 - X_rand);  
            end
            
            % --- Experience Attack ---
            Positions_attempt(i, :) = Positions(i, :) + (Positions(i, :) - Positions_previous(i, :)) .* randn;
            [Positions_attempt(i, :)] = bandcheck(lb, ub, Positions_attempt(i, :));
            
            X2 = fix(sort(Positions_attempt(i, :)));
            Positions_attempt(i, :) = X2;
            
            % Evaluate attempt
            fitattempt = tryKapur(prob, dim, X2);
            t = t + 1;
            
            if fitattempt > fitness(i)
                Positions(i, :) = Positions_attempt(i, :);
                H(i) = round(rand); % Switch Host
                fitness(i) = fitattempt;
            else   
                % Host Feeding (Remora Strategy)
                A = (2 * a1 * r1 - a1);                                                    
                C = abs(sin(rand * t)); % Remora factor 
                Positions(i, :) = Positions(i, :) - A * (Positions(i, :) - C * Best_pos);     
            end
            
            if t <= Max_iter
                Convergence_curve(t) = Best_score;
            end
            
            % --- Random Walk and Sprint Predation Strategy ---
            if t < Max_iter / 2
                % Random Walk
                rand_idx1 = randi([1 SearchAgents_no]);
                rand_idx2 = randi([1 SearchAgents_no]);
                Positions_random_walk = Best_pos + rand * (Positions(rand_idx1, :) - Positions(rand_idx2, :));
                
                Positions_random_walk = bandcheck(lb, ub, Positions_random_walk);
                X3 = fix(sort(Positions_random_walk));
                fit_random_walk = tryKapur(prob, dim, X3);
                t = t + 1;
                
                if fit_random_walk > fitness(i)
                    Positions(i, :) = X3; % Update if better
                    fitness(i) = fit_random_walk;
                end
                if t <= Max_iter, Convergence_curve(t) = Best_score; end
            else
                % Sprint Predation
                fast = exp(1 - Max_iter / t);
                Positions_fast_predation = Positions(i, :) + fast * Best_pos * randi([-1 1]);
                
                Positions_fast_predation = bandcheck(lb, ub, Positions_fast_predation);
                X4 = fix(sort(Positions_fast_predation));
                fit_fast_predation = tryKapur(prob, dim, X4);
                t = t + 1;
                
                if fit_fast_predation > fitness(i)
                    Positions(i, :) = X4; % Update if better
                    fitness(i) = fit_fast_predation;
                end
                if t <= Max_iter, Convergence_curve(t) = Best_score; end
            end
            
            % --- Elite Learning Strategy ---
            a_learn = log(1 + Max_iter / t + rand);
            sf_learn = exp(sin(1 + Max_iter / t + rand));
            
            % Positive Direction
            Positions_sf_Positive = bandcheck(lb, ub, a_learn * Positions(i, :) + sf_learn * Best_pos);
            X5 = fix(sort(Positions_sf_Positive));
            fit_sf_Positive = tryKapur(prob, dim, X5);
            t = t + 1;
            if t <= Max_iter, Convergence_curve(t) = Best_score; end
            
            % Negative Direction
            Positions_sf_Negative = bandcheck(lb, ub, a_learn * Positions(i, :) - sf_learn * Best_pos);
            X6 = fix(sort(Positions_sf_Negative));
            fit_sf_Negative = tryKapur(prob, dim, X6);       
            t = t + 1;
            if t <= Max_iter, Convergence_curve(t) = Best_score; end
            
            % Selection from Elite Learning
            fitness_sf = [fit_sf_Positive, fit_sf_Negative];
            Positions_sf = [X5; X6];
            [fit_val, idx] = max(fitness_sf);
            
            if fit_val > fitness(i)
                Positions(i, :) = Positions_sf(idx, :);
                fitness(i) = fit_val;
            end
            
            if t >= Max_iter
                break;
            end
        end
        
        Positions_previous = Positions;
        if t <= Max_iter
            Convergence_curve(t) = Best_score;
        end
    end
    
    % Return actual convergence curve size
    Convergence_curve1 = Convergence_curve(1:min(t, Max_iter));  
end

%% Helper Function: Boundary Check
function [res_pos] = bandcheck(lb, ub, pos)
    % Constrain particle positions within [lb, ub]
    Flag4ub = pos > ub;
    Flag4lb = pos < lb;
    res_pos = (pos .* (~(Flag4ub + Flag4lb))) + ub .* Flag4ub + lb .* Flag4lb;
end