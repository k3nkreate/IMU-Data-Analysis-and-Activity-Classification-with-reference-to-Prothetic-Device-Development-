%APPENDIX B: ARTIFICIAL NEURAL NETWORK (ANN)
%===========================================
clear; clc; close all; rng(0);

%% LOAD DATA 
S  = load('global_train_bundle.mat');
X  = S.globalTrainX;     % [N x 441]
Y  = S.globalTrainY;     % categorical [N x 1]
classNames = S.classNames;
card = S.dataCard;

T  = load('global_test_bundle.mat');
Xte = T.globalTestX;
Yte = T.globalTestY;

% Ensure categorical + aligned class order
Y   = categorical(Y(:));
Yte = categorical(Yte(:), categories(Y));

fprintf("Train: %d samples | %d features\n", size(X,1), size(X,2));
fprintf("Test : %d samples\n\n", size(Xte,1));

%% "one-hot encode" 
% Ensure labels are categorical column vectors and aligned
Y   = categorical(Y(:));
Yte = categorical(Yte(:), categories(Y));

% Inputs / Targets for training
inputs  = X';                      % [441 x N]
targets = onehotencode(Y, 2)';     % [numClasses x N]

%%  'patternnet' function and train  
net = patternnet([50 25]);
net.divideParam.trainRatio = 0.70;
net.divideParam.valRatio   = 0.15;
net.divideParam.testRatio  = 0.15;
net.trainParam.showWindow  = 0;

% Train
[net, tr] = train(net, inputs, targets);

%% confusion matrix

inputs_te  = Xte';                   % [441 x Ntest]
targets_te = onehotencode(Yte,2)';   % [numClasses x Ntest]

outputs_te = net(inputs_te);

[c_te, ~] = confusion(targets_te, outputs_te);
acc_te = 1 - c_te;

fprintf('\n=== ANN RESULTS (Held-out test bundle) ===\n');
fprintf('Test Accuracy: %.2f%%\n', acc_te*100);
fprintf('Test Classification Error: %.4f\n', c_te);

% Confusion plots
figure;
plotconfusion(targets_te, outputs_te);
title('ANN Confusion Matrix (Held-out Test Bundle)');

% Confusionchart (categorical labels)
[~, predIdx] = max(outputs_te, [], 1);
cats = categories(Y);
predLabels = categorical(cats(predIdx))';

figure;
confusionchart(Yte, predLabels);
title('ANN Confusion Matrix (Test)');