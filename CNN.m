%APPENDIX C: CONVOLUTIONAL NEURAL NETWORK (CNN)
%=============================================
clc; clear; close all; rng(0);

%% LOAD data
S  = load('global_train_bundle.mat');
X  = S.globalTrainX;     % [N x 441]
Y  = S.globalTrainY;     % categorical [N x 1]
classNames = cellstr(S.classNames(:));

T  = load('global_test_bundle.mat');
Xte = T.globalTestX;     % [Ntest x 441]
Yte = T.globalTestY;     % categorical [Ntest x 1]

% Ensure categorical + aligned categories
Y   = categorical(Y,  classNames, classNames);
Yte = categorical(Yte, classNames, classNames);

fprintf("Train samples: %d | Features: %d\n", size(X,1), size(X,2));
fprintf("Test  samples: %d\n\n", size(Xte,1));

%% Split Data 

cv = cvpartition(Y,'HoldOut',0.2);
Xtr = X(training(cv),:);   Ytr = Y(training(cv));
Xva = X(test(cv),:);       Yva = Y(test(cv));

%% NORMALISE data 
mu  = mean(Xtr, 1);
sig = std(Xtr, 0, 1);
sig(sig==0) = 1;

Xtr_n = (Xtr - mu) ./ sig;
Xva_n = (Xva - mu) ./ sig;
Xte_n = (Xte - mu) ./ sig;

%% Reshape


Xtr4D = reshape(Xtr_n', [441 1 1 size(Xtr_n,1)]);
Xva4D = reshape(Xva_n', [441 1 1 size(Xva_n,1)]);
Xte4D = reshape(Xte_n', [441 1 1 size(Xte_n,1)]);

%% TRAIN + TUNE model
layers = [
    imageInputLayer([441 1 1], 'Normalization','none','Name','input')

    convolution2dLayer([7 1], 16, 'Padding','same','Name','conv1')
    batchNormalizationLayer('Name','bn1')
    reluLayer('Name','relu1')
    maxPooling2dLayer([2 1], 'Stride',[2 1], 'Name','pool1')

    convolution2dLayer([5 1], 32, 'Padding','same','Name','conv2')
    batchNormalizationLayer('Name','bn2')
    reluLayer('Name','relu2')
    maxPooling2dLayer([2 1], 'Stride',[2 1], 'Name','pool2')

    dropoutLayer(0.3,'Name','drop')

    fullyConnectedLayer(numel(classNames), 'Name','fc')
    softmaxLayer('Name','sm')
    classificationLayer('Name','out')
];
%% TRAINING 

options = trainingOptions('adam', ...
    'MaxEpochs', 40, ...
    'MiniBatchSize', 128, ...
    'InitialLearnRate', 1e-3, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', {Xva4D, Yva}, ...
    'ValidationFrequency', 30, ...
    'ValidationPatience', 5, ...     % early stopping
    'Verbose', false, ...
    'Plots', 'training-progress');

net = trainNetwork(Xtr4D, Ytr, layers, options);

%% VALIDATION RESULTS TEST RESULTS
predTr = classify(net, Xtr4D);
predVa = classify(net, Xva4D);
predTe = classify(net, Xte4D);

accTr = mean(predTr == Ytr); errTr = 1-accTr;
accVa = mean(predVa == Yva); errVa = 1-accVa;
accTe = mean(predTe == Yte); errTe = 1-accTe;

fprintf("\n=== CNN RESULTS (Feature-vector CNN) ===\n");
fprintf("Train Accuracy: %.2f%% | Error: %.4f\n", 100*accTr, errTr);
fprintf("Val   Accuracy: %.2f%% | Error: %.4f\n", 100*accVa, errVa);
fprintf("Test  Accuracy: %.2f%% | Error: %.4f\n", 100*accTe, errTe);

figure; confusionchart(Yva, predVa); title('CNN Confusion Matrix (Validation)');
figure; confusionchart(Yte, predTe); title('CNN Confusion Matrix (Test)');

disp("Test prediction distribution:");
disp(countcats(predTe));