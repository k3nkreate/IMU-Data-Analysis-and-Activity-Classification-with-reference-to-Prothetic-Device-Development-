%APPENDIX D: SUPPORT VECTOR MACHINE (SVM)
%========================================
clear; clc; close all; rng(0);

%% LOAD DATA 
S  = load('global_train_bundle.mat');
X  = S.globalTrainX;     % [N x 441]
Y  = S.globalTrainY;     % categorical [N x 1]
classNames = cellstr(S.classNames(:));  

T  = load('global_test_bundle.mat');
Xte = T.globalTestX;
Yte = T.globalTestY;

% Force consistent label set and order across train/test
Y   = categorical(Y,  classNames, classNames);
Yte = categorical(Yte, classNames, classNames);

fprintf("Train: %d samples | %d features\n", size(X,1), size(X,2));
fprintf("Test : %d samples\n\n", size(Xte,1));

%% split TRAINING and VALIDATION data 
cv = cvpartition(Y,'HoldOut',0.2);
Xtr = X(training(cv),:);  Ytr = Y(training(cv));
Xva = X(test(cv),:);      Yva = Y(test(cv));

%% TRAIN data 
mu  = mean(Xtr,1);
sig = std(Xtr,0,1);
sig(sig==0) = 1;

Xtr_n = (Xtr - mu)./sig;
Xva_n = (Xva - mu)./sig;
Xte_n = (Xte - mu)./sig;

counts = countcats(Ytr);
wPerClass = (1 ./ counts);
wPerClass = wPerClass / mean(wPerClass);

Wtr = zeros(size(Ytr));
for i = 1:numel(classNames)
    Wtr(Ytr == classNames{i}) = wPerClass(i);
end

%% Hyperparamater for tuning
t = templateSVM('KernelFunction','rbf','Standardize',false);

svmModel = fitcecoc( ...
    Xtr_n, Ytr, ...
    'Learners', t, ...
    'Weights', Wtr, ...
    'Coding','onevsone', ...
    'ClassNames', categorical(classNames), ...
    'OptimizeHyperparameters', {'BoxConstraint','KernelScale'}, ...
    'HyperparameterOptimizationOptions', struct( ...
        'KFold',5, ...
        'MaxObjectiveEvaluations',30, ...
        'ShowPlots',true, ...
        'Verbose',1) );

%% Confusion matrix

predTr = predict(svmModel, Xtr_n);
predVa = predict(svmModel, Xva_n);
predTe = predict(svmModel, Xte_n);

accTr = mean(predTr == Ytr);  errTr = 1-accTr;
accVa = mean(predVa == Yva);  errVa = 1-accVa;
accTe = mean(predTe == Yte);  errTe = 1-accTe;

fprintf("\n=== SVM RESULTS (ALL FEATURES) ===\n");
fprintf("Train Accuracy: %.2f%% | Error: %.4f\n", 100*accTr, errTr);
fprintf("Val   Accuracy: %.2f%% | Error: %.4f\n", 100*accVa, errVa);
fprintf("Test  Accuracy: %.2f%% | Error: %.4f\n", 100*accTe, errTe);

figure; confusionchart(Yva, predVa); title('SVM Confusion Matrix (Validation)');
figure; confusionchart(Yte, predTe); title('SVM Confusion Matrix (Test)');

disp("Test prediction distribution:");
disp(countcats(predTe));