function [Best_score, Best_pos, Convergence_curve1] = MSROA(SearchAgents_no, Max_iter, lb, ub, dim, prob, mau_t)
% MSROA: Multi-strategy Remora Optimization Algorithm
% 
% This function implements the MSROA algorithm for multi-level thresholding 
% image segmentation as described in the paper:
% "Multi-strategy Remora Optimization Algorithm for Color Multi-Threshold Image Segmentation"
%
% Inputs:
%   SearchAgents_no - Number of search agents (population size)
%   Max_iter        - Maximum number of function evaluations (or iterations)
%   lb              - Lower bound of the search space
%   ub              - Upper bound of the search space
%   dim             - Dimension of the problem (Number of thresholds)
%   prob            - Probability distribution of the image histogram
%   mau_t           - Mean gray level of the image (for Otsu's method)
%
% Outputs:
%   Best_score      - The best objective function value found
%   Best_pos        - The best threshold configuration found
%   Convergence_curve1 - The convergence curve of the optimization process
%
% -------------------------------------------------------------------------

    %% Initialization
    % Initialize Best position and score
    Best_pos = zeros(1, dim);
    Best_score = -inf; % Initialize to -inf for maximization problems (Otsu/Kapur)

    % Initialize the positions of search agents
    Positions = initialization(SearchAgents_no, dim, ub, lb);
    
    % Initialize auxiliary variables
    Positions_attempt = zeros(SearchAgents_no, dim);
    Positions_previous = initialization(SearchAgents_no, dim, ub, lb);
    
    % Convergence curve to store best score at each evaluation
    % Note: The logic below increments 't' multiple times per loop, 
    % so size is pre-allocated but might need trimming at the end.
    Convergence_curve = zeros(1, Max_iter + 100); % Add buffer to avoid index overflow
    
    fitness = zeros(1, SearchAgents_no);
    H = round(rand(1, SearchAgents_no)); % H vector for strategy selection (Host switching)
    t = 0; % Evaluation counter (Function Evaluation Number - FEN)

    %% Main Optimization Loop
    while t < Max_iter    
        
        %% 1. Evaluation and Boundary Handling
        for i = 1:size(Positions, 1)
            
            % Boundary check and correction
            Positions(i, :) = bandcheck(lb, ub, Positions(i, :));
            
            % Calculate objective function (Otsu's method)
            % Sort and fix to ensure integer thresholds
            X1 = fix(sort(Positions(i, :))); 
            Positions(i, :) = X1;
            
            % Evaluate fitness
            fitness(i) = tryOtsu(prob, dim, X1, mau_t); 
            
            % Increment evaluation counter
            t = t + 1;
            
            % Update the Global Best Solution
            if fitness(i) > Best_score 
                Best_score = fitness(i); 
                Best_pos = Positions(i, :);
            end
            
            % Record convergence
            if t <= Max_iter
                Convergence_curve(t) = Best_score;
            else
                break;
            end
        end
        
        if t >= Max_iter, break; end

        %% 2. Conjugate Priors Random Restart Strategy
        % Improves diversity to avoid local optima
        alpha_param = 5 * rand;
        beta_param = 5 * rand;
        r = betarnd(alpha_param, beta_param); % Beta distribution random number
        
        % Restart half of the population if condition met
        if t > r * Max_iter
            [~, I] = sort(fitness);
            for i = 1:SearchAgents_no
                if I(i) > 0.5 * SearchAgents_no % Re-initialize worse half
                     Positions(I(i), :) = lb + (ub - lb) .* rand(1, dim);
                end
            end
        end
        
        %% 3. Position Update Phase
        for i = 1:size(Positions, 1)     
            if t >= Max_iter, break; end

            a1 = 2 - t * (2 / Max_iter);  % Linear decreasing factor
            r1 = rand();
            
            % --- Host Switching Mechanism ---
            if H(i) == 0  
                % Whale Optimization Algorithm (WOA) Strategy
                a2 = -1 + t * ((-1) / Max_iter); 
                l = (a2 - 1) * rand + 1;
                distance2Leader = abs(Best_pos - Positions(i, :));
                Positions(i, :) = distance2Leader * exp(l) .* cos(l .* 2 * pi) + Best_pos;    
                
            elseif H(i) == 1 
                % Sailfish Optimization (SFO) Strategy
                rand_leader_index = floor(SearchAgents_no * rand() + 1);
                X_rand = Positions(rand_leader_index, :);
                Positions(i, :) = Best_pos - (rand * (Best_pos + X_rand) / 2 - X_rand);  
            end
            
            % --- Experience Attack (Local Exploration) ---
            Positions_attempt(i, :) = Positions(i, :) + (Positions(i, :) - Positions_previous(i, :)) .* randn;
            Positions_attempt(i, :) = bandcheck(lb, ub, Positions_attempt(i, :));
            
            X2 = fix(sort(Positions_attempt(i, :)));
            Positions_attempt(i, :) = X2;
            fitattempt = tryOtsu(prob, dim, X2, mau_t);
            t = t + 1;
            
            % Greedy selection for Experience Attack
            if fitattempt > fitness(i)
                Positions(i, :) = Positions_attempt(i, :);
                H(i) = round(rand); % Switch host preference
                fitness(i) = fitattempt;
            else   
                % Host Feeding (Remora factor)
                A = (2 * a1 * r1 - a1);                                                    
                C = abs(sin(rand * t)); % Remora factor 
                Positions(i, :) = Positions(i, :) - A * (Positions(i, :) - C * Best_pos);     
            end
            
            if t <= Max_iter
                Convergence_curve(t) = Best_score;
            end
            
            % --- Random Walk & Sprint Predation Strategy ---
            if t < Max_iter / 2
                % Random Walk (Exploration)
                rand_idx1 = randi([1 SearchAgents_no]);
                rand_idx2 = randi([1 SearchAgents_no]);
                Positions_random_walk = Best_pos + rand * (Positions(rand_idx1, :) - Positions(rand_idx2, :));
                
                Positions_random_walk = bandcheck(lb, ub, Positions_random_walk);
                X3 = fix(sort(Positions_random_walk));
                fit_random_walk = tryOtsu(prob, dim, X3, mau_t);
                t = t + 1;
                
                if fit_random_walk > fitness(i)
                    Positions(i, :) = X3;
                    fitness(i) = fit_random_walk;
                end
            else
                % Sprint Predation (Exploitation)
                fast = exp(1 - Max_iter / t);
                Positions_fast_predation = Positions(i, :) + fast * Best_pos * randi([-1 1]);
                
                Positions_fast_predation = bandcheck(lb, ub, Positions_fast_predation);
                X4 = fix(sort(Positions_fast_predation));
                fit_fast_predation = tryOtsu(prob, dim, X4, mau_t);
                t = t + 1;
                
                if fit_fast_predation > fitness(i)
                    Positions(i, :) = X4;
                    fitness(i) = fit_fast_predation;
                end
            end
            
            if t <= Max_iter
                Convergence_curve(t) = Best_score;
            end

            % --- Elite Learning Strategy ---
            if t >= Max_iter, break; end
            
            a_learn = log(1 + Max_iter / t + rand);
            sf_learn = exp(sin(1 + Max_iter / t + rand));
            
            % Positive direction
            Positions_sf_Positive = bandcheck(lb, ub, a_learn * Positions(i, :) + sf_learn * Best_pos);
            X5 = fix(sort(Positions_sf_Positive));
            fit_sf_Positive = tryOtsu(prob, dim, X5, mau_t);
            t = t + 1;
            if t <= Max_iter, Convergence_curve(t) = Best_score; end
            
            % Negative direction
            Positions_sf_Negative = bandcheck(lb, ub, a_learn * Positions(i, :) - sf_learn * Best_pos);
            X6 = fix(sort(Positions_sf_Negative));
            fit_sf_Negative = tryOtsu(prob, dim, X6, mau_t);
            t = t + 1;
            if t <= Max_iter, Convergence_curve(t) = Best_score; end
            
            % Select best from Elite Learning
            fitness_sf = [fit_sf_Positive, fit_sf_Negative];
            Positions_sf = [X5; X6];
            [fit_val, idx] = max(fitness_sf);
            
            if fit_val > fitness(i)
                Positions(i, :) = Positions_sf(idx, :);
                fitness(i) = fit_val;
            end
            
        end
        
        Positions_previous = Positions;
        if t <= Max_iter
            Convergence_curve(t) = Best_score;
        end
    end

    % Return the final convergence curve trimmed to Max_iter
    Convergence_curve1 = Convergence_curve(1:min(t, Max_iter));
    
end

%% Helper Function: Boundary Check
function [res_pos] = bandcheck(lb, ub, pos)
    % Constrain particle positions within [lb, ub]
    Flag4ub = pos > ub;
    Flag4lb = pos < lb;
    res_pos = (pos .* (~(Flag4ub + Flag4lb))) + ub .* Flag4ub + lb .* Flag4lb;
end