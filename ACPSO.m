function [gBestScore, gBest, cg_curve] = ACPSO(N, MaxFEs, lb, ub, dim, fobj, func_num)
    % Parameter Initialization
    if max(size(ub)) == 1
        ub = ub .* ones(1, dim);
        lb = lb .* ones(1, dim);
    end

    % Reinforcement Learning Parameter Configuration
    stateDim = 4;            % State Dimension
    actionDim = 3;           % Action Dimension(w,c1,c2)
    gamma = 0.7;             % Discount Factor
    alpha_actor = 0.0006;    % Actor Learning Rate
    alpha_critic = 0.0005;   % Critic Learning Rate
    param_bounds = [0.4 1.2; 1.0 2.0; 1.0 2.0]; % Parameter Bounds

    actor = 0.001*randn(stateDim, actionDim);
    critic = 0.001*randn(stateDim, 1);

    [pos, vel] = initialization(N, dim, ub, lb);
    Vmax = 0.2*(ub - lb);

    pBestScore = inf(N, 1);
    pBest = pos;
    gBestScore = inf;
    gBest = zeros(1, dim);
    
    FEs = 0;
    for i = 1:N
        fitness = fobj(pos(i,:)', func_num);
        pBestScore(i) = fitness;
        if fitness < gBestScore
            gBestScore = fitness;
            gBest = pos(i,:);
        end
    end
    FEs = FEs + N; 
    
    current_w = 0.5;
    current_c1 = 1.45;
    current_c2 = 1.55;
    iter = 1;
    cg_curve = []; 
    cg_curve(iter) = gBestScore;
    while (FEs < MaxFEs)
      
        current_state = build_state(iter, 1000, gBestScore, pBestScore, pos);

        [action, action_prob] = select_action(actor, current_state);
        [new_w, new_c1, new_c2] = update_parameters(current_w, current_c1, current_c2, action, param_bounds);
        
        current_w = new_w;
        current_c1 = new_c1;
        current_c2 = new_c2;

        [pos, vel, pBest, pBestScore, gBest, gBestScore] = ...
            hybrid_pso_iteration(pos, vel, pBest, pBestScore, gBest, gBestScore,...
            current_w, current_c1, current_c2, Vmax, fobj, func_num, ub, lb);
        FEs = FEs + N;

        [pos, pBest, pBestScore, gBest, gBestScore, add_FEs] = ...
            enhanced_crossover_mutation(pos, pBest, pBestScore, gBest, gBestScore,...
            fobj, func_num, ub, lb);
        FEs = FEs + add_FEs;

        reward = -gBestScore;
        next_state = build_state(iter+1, 1000, gBestScore, pBestScore, pos);
        td_error = reward + gamma*(critic'*next_state) - (critic'*current_state);
        critic = critic + alpha_critic*td_error*current_state;

        policy_gradient = action_prob;
        policy_gradient(action) = policy_gradient(action) - 1;
        actor = actor - alpha_actor*td_error*(current_state*policy_gradient');

        iter = iter + 1;
        cg_curve(iter) = gBestScore;
    end
end

function [pos, pBest, pBestScore, gBest, gBestScore, add_FEs] = ...
    enhanced_crossover_mutation(pos, pBest, pBestScore, gBest, gBestScore,...
    fobj, func_num, ub, lb)

    [N, dim] = size(pos);
    add_FEs = 0;
    
 
    for i = 1:2:N-1
        parent1 = pos(i,:);
        parent2 = pos(i+1,:);
        
        cp1 = randi(dim-1);
        cp2 = randi([cp1+1 dim]);
        
        child1 = [parent1(1:cp1), parent2(cp1+1:cp2), parent1(cp2+1:end)];
        child2 = [parent2(1:cp1), parent1(cp1+1:cp2), parent2(cp2+1:end)];

        child1 = max(min(child1, ub), lb);
        child2 = max(min(child2, ub), lb);
        
        fit1 = fobj(child1', func_num);
        fit2 = fobj(child2', func_num);
        add_FEs = add_FEs + 2;
        
        if fit1 < pBestScore(i)
            pos(i,:) = child1;
            pBest(i,:) = child1;
            pBestScore(i) = fit1;
        end
        if fit2 < pBestScore(i+1)
            pos(i+1,:) = child2;
            pBest(i+1,:) = child2;
            pBestScore(i+1) = fit2;
        end
    end

 
    mutation_rate = 0.0733;
    for i = 1:N
        if rand() < mutation_rate
            j = randi(dim);
            delta = (ub(j)-lb(j)) * randn() * 0.01;
            new_pos = pos(i,j) + delta;
            pos(i,j) = max(min(new_pos, ub(j)), lb(j));
            
            fitness = fobj(pos(i,:)', func_num);
            add_FEs = add_FEs + 1;
            
            if fitness < pBestScore(i)
                pBestScore(i) = fitness;
                pBest(i,:) = pos(i,:);
            end
            if fitness < gBestScore
                gBestScore = fitness;
                gBest = pos(i,:);
            end
        end
    end
end


function [w_new, c1_new, c2_new] = update_parameters(w, c1, c2, action, bounds)
    delta = 0.1*randn();
    w_new = w; c1_new = c1; c2_new = c2;
    switch action
        case 1, w_new = bound_value(w + delta, bounds(1,:));
        case 2, c1_new = bound_value(c1 + delta, bounds(2,:));
        case 3, c2_new = bound_value(c2 + delta, bounds(3,:));
    end
end

function [pos, vel] = initialization(noP, dim, ub, lb)
    pos = lb + (ub - lb).*rand(noP, dim);
    vel = zeros(noP, dim);
end

function state = build_state(iter, max_iter, gBestScore, pBestScores, positions)
    validScores = pBestScores(isfinite(pBestScores));
    if isempty(validScores)
        norm_gBest = 0; avg_fitness = 0;
    else
        min_score = min(validScores); max_score = max(validScores);
        norm_gBest = (gBestScore - min_score)/(max_score - min_score + eps);
        avg_fitness = mean(validScores);
    end
    state = [iter/max_iter; norm_gBest; avg_fitness; mean(std(positions))];
end

function [action, action_prob] = select_action(actor, state)
    logits = actor'*state;
    max_logit = max(logits);
    exp_logits = exp(logits - max_logit);
    action_prob = exp_logits / sum(exp_logits);
    if any(action_prob < 0) || abs(sum(action_prob)-1) > 1e-6
        action_prob = ones(size(logits))/length(logits);
    end
    action_prob = action_prob / sum(action_prob);
    try
        action = randsample(length(action_prob), 1, true, action_prob);
    catch
        action = randi(length(action_prob));
    end
end

function val = bound_value(v, range)
    val = max(min(v, range(2)), range(1));
end

function [pos, vel, pBest, pBestScore, gBest, gBestScore] = ...
    hybrid_pso_iteration(pos, vel, pBest, pBestScore, gBest, gBestScore,...
    w, c1, c2, Vmax, fobj, func_num, ub, lb)
    for i = 1:size(pos,1)
        vel(i,:) = w*vel(i,:) + c1*rand()*(pBest(i,:)-pos(i,:)) + c2*rand()*(gBest - pos(i,:));
        vel(i,:) = sign(vel(i,:)).*min(abs(vel(i,:)), Vmax);
        
        pos(i,:) = pos(i,:) + vel(i,:);
        pos(i,:) = max(min(pos(i,:), ub), lb);
        
        fitness = fobj(pos(i,:)', func_num);
        if fitness < pBestScore(i)
            pBestScore(i) = fitness;
            pBest(i,:) = pos(i,:);
        end
        if fitness < gBestScore
            gBestScore = fitness;
            gBest = pos(i,:);
        end
    end
end